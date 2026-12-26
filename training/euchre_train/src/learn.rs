//! The learning step: REINFORCE with a learned baseline and an entropy bonus
//! (the recipe of fox-lite's best run), and AdamW.
//!
//!   advantage = result - value
//!   loss = mean(-advantage * log p(move) + (value - result)^2 - bonus * entropy)

use euchre_core::encode::PACKED;
use euchre_core::hand::PASS;
use tch::{no_grad, Kind, Tensor};

use crate::net::{self, Io};
use crate::play::Decisions;

/// Rows per backward pass. Their gradients add up to one step.
const PIECE: i64 = 8192;
const BETA1: f64 = 0.9;
const BETA2: f64 = 0.999;
const WEIGHT_DECAY: f64 = 1e-4;
const MAX_NORM: f64 = 1.0;
/// How much of the old average each step keeps.
const AVERAGE: f64 = 0.999;

pub struct Learner {
    pub weights: Tensor,
    /// The same memory as `weights`, by layer, tracking gradients.
    params: Vec<Tensor>,
    pub m1: Tensor,
    pub m2: Tensor,
    /// A running average of the weights: usually plays better than the latest.
    pub average: Tensor,
    pub step: i64,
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
    pub bid_entropy: f64,
    pub card_entropy: f64,
}

impl Learner {
    pub fn new(weights: Tensor) -> Learner {
        let (m1, m2, average) = (weights.zeros_like(), weights.zeros_like(), weights.copy());
        Learner::resume(weights, m1, m2, average, 0)
    }

    pub fn resume(weights: Tensor, m1: Tensor, m2: Tensor, average: Tensor, step: i64) -> Learner {
        let params = net::pieces(&weights).iter().map(|t| t.detach().set_requires_grad(true)).collect();
        Learner { weights, params, m1, m2, average, step }
    }

    /// The gradient of the loss over `d`, as one flat tensor.
    pub fn gradient(&mut self, io: &Io, d: &Decisions, bonus: Bonus) -> (Tensor, StepStats) {
        let rows = d.moves.len() as i64;
        let packed = Tensor::from_slice(&d.packed).view([rows, PACKED as i64]).to_device(io.device);
        let legal = Tensor::from_slice(&d.legal).to_device(io.device);
        let moves = Tensor::from_slice(&d.moves).to_kind(Kind::Int64).to_device(io.device);
        let results = Tensor::from_slice(&d.results).to_device(io.device);
        // Value loss, entropy of bids, entropy of cards, number of bids.
        let mut sums = Tensor::zeros([4], (Kind::Float, io.device));

        for start in (0..rows).step_by(PIECE as usize) {
            let n = PIECE.min(rows - start);
            let cut = |t: &Tensor| t.narrow(0, start, n);
            let (legal, result) = (cut(&legal), cut(&results));
            let (scores, value) = net::forward(&net::cast(&self.params), &io.unpack(&cut(&packed)));
            let log_p = io.hide_illegal(&scores, &legal).log_softmax(1, Kind::Float);
            let chosen = log_p.gather(1, &cut(&moves).unsqueeze(1), false).squeeze_dim(1);
            let entropy = -(log_p.exp() * &log_p).sum_dim_intlist(1, false, Kind::Float);
            let is_bid = legal.bitwise_right_shift_tensor_scalar(PASS as i64).bitwise_and(1i64).to_kind(Kind::Float);
            let bonus = &is_bid * (bonus.bids - bonus.cards) + bonus.cards;

            let advantage = &result - value.detach();
            let value_loss = (value - &result).square();
            let loss = &value_loss - advantage * chosen - bonus * &entropy;
            (loss.sum(Kind::Float) / rows as f64).backward();
            no_grad(|| {
                let bids = &entropy * &is_bid;
                let parts = [
                    value_loss.sum(Kind::Float),
                    bids.sum(Kind::Float),
                    (entropy - &bids).sum(Kind::Float),
                    is_bid.sum(Kind::Float),
                ];
                let _ = sums.g_add_(&Tensor::stack(&parts, 0));
            });
        }
        let gradient = no_grad(|| {
            let parts: Vec<Tensor> = self.params.iter().map(|t| t.grad().reshape([-1])).collect();
            // Copy them out before clearing them: `parts` shares their memory.
            let gradient = Tensor::cat(&parts, 0);
            self.params.iter_mut().for_each(|t| t.zero_grad());
            gradient
        });
        let s = Vec::<f32>::try_from(sums).expect("sums");
        let stats = StepStats {
            value_loss: s[0] as f64 / rows as f64,
            bid_entropy: (s[1] / s[3]) as f64,
            card_entropy: s[2] as f64 / (rows as f64 - s[3] as f64),
        };
        (gradient, stats)
    }

    /// One AdamW step down `gradient`, after clipping it.
    pub fn update(&mut self, mut gradient: Tensor, rate: f64) {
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
            let _ = self.average.lerp_(&self.weights, 1.0 - AVERAGE);
        })
    }
}
