//! The learning step: REINFORCE with a learned baseline and an entropy bonus
//! (the recipe of fox-lite's best run), and AdamW.
//!
//!   advantage = result - expected
//!   loss = mean(-advantage * log p(move) + (value - result)^2 - bonus * entropy)
//!
//! `expected` is the player network's own value, or the helper's if there is
//! one. The helper sees every hand, so its forecasts are better and the network
//! learns less from luck. The move was chosen without the hidden cards, so using
//! them here doesn't bias what it learns.
//!
//! With search, decisions in tricks 2 to 4 learn from every legal card, not just
//! the one played (`try_cards` in play.rs finds the points each one makes):
//!
//!   worth = points - bonus * log p(card)
//!   policy loss = sum over cards(-share * (worth - average worth) * log p(card))
//!
//! A card's share is its odds to some power, and the shares add up to 1. The
//! average is weighted by them too. With a power of 1, this is the gradient above
//! averaged over all the cards. With 1/2, unlikely cards count more: a card with
//! 1% odds about a tenth as much as the favourite, instead of a hundredth.

use euchre_core::encode::{HIDDEN, PACKED};
use euchre_core::hand::PASS;
use tch::{no_grad, Kind, Tensor};

use crate::net::{self, Io, Which};
use crate::play::Decisions;

/// Rows per backward pass. Their gradients add up to one step.
const PIECE: i64 = 8192;
const BETA1: f64 = 0.9;
const BETA2: f64 = 0.999;
const WEIGHT_DECAY: f64 = 1e-4;
const MAX_NORM: f64 = 1.0;
/// How much of the old average each step keeps.
const AVERAGE: f64 = 0.999;

/// A network being trained, with AdamW's state.
pub struct Trained {
    pub weights: Tensor,
    /// The same memory as `weights`, by layer, tracking gradients.
    params: Vec<Tensor>,
    pub m1: Tensor,
    pub m2: Tensor,
    pub step: i64,
}

impl Trained {
    pub fn new(weights: Tensor, which: Which) -> Trained {
        let (m1, m2) = (weights.zeros_like(), weights.zeros_like());
        Trained::resume(weights, which, m1, m2, 0)
    }

    pub fn resume(weights: Tensor, which: Which, m1: Tensor, m2: Tensor, step: i64) -> Trained {
        let params = net::pieces(&weights, which).iter().map(|t| t.detach().set_requires_grad(true)).collect();
        Trained { weights, params, m1, m2, step }
    }

    /// The gradient gathered so far, as one flat tensor. Clears it.
    fn take_gradient(&mut self) -> Tensor {
        no_grad(|| {
            let parts: Vec<Tensor> = self.params.iter().map(|t| t.grad().reshape([-1])).collect();
            // Copy them out before clearing them: `parts` shares their memory.
            let gradient = Tensor::cat(&parts, 0);
            self.params.iter_mut().for_each(|t| t.zero_grad());
            gradient
        })
    }

    /// One AdamW step down `gradient`, after clipping it.
    fn update(&mut self, mut gradient: Tensor, rate: f64) {
        no_grad(|| {
            self.step += 1;
            let size = gradient.norm().double_value(&[]);
            assert!(size.is_finite(), "the gradient isn't finite at step {}", self.step);
            let _ = gradient.g_mul_scalar_((MAX_NORM / (size + 1e-6)).min(1.0));
            let _ = self.m1.lerp_(&gradient, 1.0 - BETA1);
            let _ = self.m2.g_mul_scalar_(BETA2);
            let _ = self.m2.addcmul_(&gradient, &(&gradient * (1.0 - BETA2)));
            let fix1 = 1.0 - BETA1.powf(self.step as f64);
            let fix2 = 1.0 - BETA2.powf(self.step as f64);
            let scale = (&self.m2 / fix2).sqrt() + 1e-8;
            let _ = self.weights.g_mul_scalar_(1.0 - rate * WEIGHT_DECAY);
            let _ = self.weights.addcdiv_(&(&self.m1 * (-rate / fix1)), &scale);
        })
    }
}

pub struct Learner {
    pub player: Trained,
    /// A running average of the player's weights: it plays a little better than
    /// the latest ones.
    pub average: Tensor,
    pub helper: Option<Trained>,
}

/// The entropy bonus for bids and for cards (discards count as cards).
#[derive(Clone, Copy)]
pub struct Bonus {
    pub bids: f64,
    pub cards: f64,
}

#[derive(Clone, Copy, Default)]
pub struct StepStats {
    pub value_loss: f64,
    pub helper_loss: f64,
    pub bid_entropy: f64,
    pub card_entropy: f64,
}

/// The gradients of one batch, each a flat tensor.
pub struct Gradients {
    pub player: Tensor,
    pub helper: Option<Tensor>,
}

impl Learner {
    pub fn new(weights: Tensor) -> Learner {
        Learner { average: weights.copy(), player: Trained::new(weights, Which::Player), helper: None }
    }

    /// `search` is the power that turns odds into shares, if the search tried every card.
    pub fn gradients(&mut self, io: &Io, d: &Decisions, bonus: Bonus, search: Option<f64>) -> (Gradients, StepStats) {
        let rows = d.moves.len() as i64;
        let bytes = |b: &[u8], width: usize| Tensor::from_slice(b).view([rows, width as i64]).to_device(io.device);
        let (packed, hidden) = (bytes(&d.packed, PACKED), bytes(&d.hidden, HIDDEN));
        let legal = Tensor::from_slice(&d.legal).to_device(io.device);
        let moves = Tensor::from_slice(&d.moves).to_kind(Kind::Int64).to_device(io.device);
        let results = Tensor::from_slice(&d.results).to_device(io.device);
        let searched = search.map(|power| {
            let points = Tensor::from_slice(&d.tried).view([rows, -1]).to_device(io.device);
            (power, Tensor::from_slice(&d.searched).to_device(io.device), points)
        });
        // Value loss, helper loss, entropy of bids, entropy of cards, number of bids.
        let mut sums = Tensor::zeros([5], (Kind::Float, io.device));

        for start in (0..rows).step_by(PIECE as usize) {
            let n = PIECE.min(rows - start);
            let cut = |t: &Tensor| t.narrow(0, start, n);
            let (packed, legal, result) = (cut(&packed), cut(&legal), cut(&results));
            let (scores, value) = net::forward(&net::cast(&self.player.params), &io.unpack(&packed));
            let log_p = io.hide_illegal(&scores, &legal).log_softmax(1, Kind::Float);
            let chosen = log_p.gather(1, &cut(&moves).unsqueeze(1), false).squeeze_dim(1);
            let entropy = -(log_p.exp() * &log_p).sum_dim_intlist(1, false, Kind::Float);
            let is_bid = legal.bitwise_right_shift_tensor_scalar(PASS as i64).bitwise_and(1i64).to_kind(Kind::Float);
            let bonus = &is_bid * (bonus.bids - bonus.cards) + bonus.cards;

            let mut expected = value.detach();
            let mut helper_loss = value.zeros_like();
            if let Some(helper) = &self.helper {
                let x = io.unpack_all(&packed, &cut(&hidden));
                let forecast = net::forward_helper(&net::cast(&helper.params), &x);
                expected = forecast.detach();
                helper_loss = (forecast - &result).square();
            }
            let value_loss = (value - &result).square();
            let mut gain = (&result - expected) * chosen + &bonus * &entropy;
            if let Some((power, searched, points)) = &searched {
                let points = cut(points).to_kind(Kind::Float) / 4.0;
                gain = every_card(&log_p, &points, &bonus, *power).where_self(&cut(searched), &gain);
            }
            let loss = &value_loss + &helper_loss - gain;
            (loss.sum(Kind::Float) / rows as f64).backward();
            no_grad(|| {
                let bids = &entropy * &is_bid;
                let parts = [&value_loss, &helper_loss, &bids, &(&entropy - &bids), &is_bid];
                let _ = sums.g_add_(&Tensor::stack(&parts.map(|t| t.sum(Kind::Float)), 0));
            });
        }
        let s = Vec::<f32>::try_from(sums).expect("sums").into_iter().map(f64::from).collect::<Vec<_>>();
        let rows = rows as f64;
        let stats = StepStats {
            value_loss: s[0] / rows,
            helper_loss: s[1] / rows,
            bid_entropy: s[2] / s[4],
            card_entropy: s[3] / (rows - s[4]),
        };
        let helper = self.helper.as_mut().map(Trained::take_gradient);
        (Gradients { player: self.player.take_gradient(), helper }, stats)
    }

    /// Take one step. With `helper_only`, the player stays as it is.
    pub fn update(&mut self, g: Gradients, rate: f64, helper_only: bool) {
        if let (Some(helper), Some(gradient)) = (&mut self.helper, g.helper) {
            helper.update(gradient, rate);
        }
        if !helper_only {
            self.player.update(g.player, rate);
            let _ = no_grad(|| self.average.lerp_(&self.player.weights, 1.0 - AVERAGE));
        }
    }
}

/// What a decision learns when the search tried every legal card (see the top of this file).
fn every_card(log_p: &Tensor, points: &Tensor, bonus: &Tensor, power: f64) -> Tensor {
    let lead = no_grad(|| {
        let share = (log_p * power).softmax(1, Kind::Float);
        let worth = points - bonus.unsqueeze(1) * log_p;
        let average = (&share * &worth).sum_dim_intlist(1, true, Kind::Float);
        share * (worth - average)
    });
    (lead * log_p).sum_dim_intlist(1, false, Kind::Float)
}
