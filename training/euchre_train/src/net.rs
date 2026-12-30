//! The network: 741 inputs -> 4 residual blocks, 512 wide -> a score for each
//! of the 33 moves, and the points it expects (divided by 4) for the player's
//! team.
//!
//! The helper is a second network, used only in training: the same body, but it
//! also sees the hidden cards, and it only predicts the result.
//!
//! All the weights live in one flat 32-bit tensor. The maths runs in 16-bit
//! (bfloat16), on a copy made with `cast`.

use std::path::Path;

use euchre_core::encode::{HIDDEN, INPUTS, PACKED};
use euchre_core::hand::MOVES;
use tch::{no_grad, Device, Kind, Tensor};

pub const WIDTH: i64 = 512;
pub const BLOCKS: usize = 4;
pub const VALUE_WIDTH: i64 = 256;
/// Hides illegal moves.
const ILLEGAL: f64 = -1e9;

/// The helper sees all of the packed bits, spares included, then the hidden ones.
const HELPER_INPUTS: usize = (PACKED + HIDDEN) * 8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Which {
    Player,
    Helper,
}

/// Every weight tensor, in order: a linear layer is its matrix then its bias, a
/// layer norm its gain then its bias.
///   stem linear; per block: norm, linear, norm, linear; policy (not in the
///   helper): norm, linear; value: norm, linear, linear
fn shapes(which: Which) -> Vec<Vec<i64>> {
    let norm = || vec![vec![WIDTH], vec![WIDTH]];
    let linear = |i: i64, o: i64| vec![vec![o, i], vec![o]];
    let inputs = if which == Which::Player { INPUTS } else { HELPER_INPUTS };
    let mut s = linear(inputs as i64, WIDTH);
    for _ in 0..2 * BLOCKS {
        s.extend(norm());
        s.extend(linear(WIDTH, WIDTH));
    }
    if which == Which::Player {
        s.extend(norm());
        s.extend(linear(WIDTH, MOVES as i64));
    }
    s.extend(norm());
    s.extend(linear(WIDTH, VALUE_WIDTH));
    s.extend(linear(VALUE_WIDTH, 1));
    s
}

/// Where the heads start in `shapes`: the player's policy, the helper's value.
pub const POLICY: usize = 2 + 8 * BLOCKS;

/// The pieces of a flat weight tensor.
pub fn pieces(flat: &Tensor, which: Which) -> Vec<Tensor> {
    let mut at = 0;
    shapes(which)
        .iter()
        .map(|shape| {
            let n = shape.iter().product::<i64>();
            at += n;
            flat.narrow(0, at - n, n).view(shape.as_slice())
        })
        .collect()
}

pub fn weight_count(which: Which) -> i64 {
    shapes(which).iter().map(|s| s.iter().product::<i64>()).sum()
}

/// Fresh random weights.
pub fn init(which: Which, device: Device) -> Tensor {
    let flat = Tensor::zeros([weight_count(which)], (Kind::Float, device));
    let all = pieces(&flat, which);
    for (i, mut t) in all.into_iter().enumerate() {
        let size = t.size();
        if let [_, inputs] = size[..] {
            // The move scores start near zero, so every legal move is about as likely.
            let r = 1.0 / (inputs as f64).sqrt() * if which == Which::Player && i == POLICY + 2 { 0.01 } else { 1.0 };
            let _ = t.uniform_(-r, r);
        } else if is_gain(which, i) {
            let _ = t.fill_(1.0);
        }
    }
    flat
}

fn is_gain(which: Which, i: usize) -> bool {
    let in_blocks = (2..POLICY).contains(&i) && (i - 2) % 4 == 0;
    in_blocks || i == POLICY || which == Which::Player && i == POLICY + 4
}

/// The weights in the precision the maths runs in.
pub fn cast(weights: &[Tensor]) -> Vec<Tensor> {
    weights.iter().map(|t| t.to_kind(Kind::BFloat16)).collect()
}

fn norm(w: &[Tensor], i: usize, x: &Tensor) -> Tensor {
    x.layer_norm([WIDTH], Some(&w[i]), Some(&w[i + 1]), 1e-5, true)
}

fn linear(w: &[Tensor], i: usize, x: &Tensor) -> Tensor {
    x.linear(&w[i], Some(&w[i + 1]))
}

fn body(w: &[Tensor], x: &Tensor) -> Tensor {
    let mut x = linear(w, 0, x);
    for i in (2..POLICY).step_by(8) {
        let h = linear(w, i + 2, &norm(w, i, &x).gelu("none"));
        x = &x + linear(w, i + 6, &norm(w, i + 4, &h).gelu("none"));
    }
    x
}

/// The value head that starts at weight `i`.
fn value(w: &[Tensor], i: usize, x: &Tensor) -> Tensor {
    let h = linear(w, i + 2, &norm(w, i, x)).gelu("none");
    linear(w, i + 4, &h).squeeze_dim(-1).to_kind(Kind::Float).tanh()
}

/// Move scores and expected result, for learning.
pub fn forward(w: &[Tensor], x: &Tensor) -> (Tensor, Tensor) {
    let x = body(w, x);
    let policy = linear(w, POLICY + 2, &norm(w, POLICY, &x));
    (policy.to_kind(Kind::Float), value(w, POLICY + 4, &x))
}

/// The helper's expected result.
pub fn forward_helper(w: &[Tensor], x: &Tensor) -> Tensor {
    value(w, POLICY, &body(w, x))
}

/// Move scores only, reusing memory as it goes: about 15% faster, but it can't
/// be learned from.
fn forward_play(w: &[Tensor], x: &Tensor) -> Tensor {
    let mut x = linear(w, 0, x);
    for i in (2..POLICY).step_by(8) {
        let h = linear(w, i + 2, &norm(w, i, &x).gelu_("none"));
        let _ = x.g_add_(&linear(w, i + 6, &norm(w, i + 4, &h).gelu_("none")));
    }
    linear(w, POLICY + 2, &norm(w, POLICY, &x)).to_kind(Kind::Float)
}

/// Turns packed positions into the network's inputs and picks moves.
pub struct Io {
    pub device: Device,
    /// 0 to 7: how far to shift a byte for each of its bits.
    shifts: Tensor,
    moves: Tensor,
}

impl Io {
    pub fn new(device: Device) -> Io {
        Io {
            device,
            shifts: Tensor::arange(8, (Kind::Uint8, device)),
            moves: Tensor::arange(MOVES as i64, (Kind::Int64, device)),
        }
    }

    /// [n, bytes] -> [n, bytes * 8] zeros and ones. Looking the bytes up in a table
    /// of 256 rows takes the GPU about 6 times as long.
    fn bits(&self, packed: &Tensor) -> Tensor {
        let size = packed.size();
        let bits = packed.unsqueeze(-1).bitwise_right_shift(&self.shifts).bitwise_and_(1i64);
        bits.to_kind(Kind::BFloat16).view([size[0], size[1] * 8])
    }

    /// The player's inputs from `encode`'s bytes.
    pub fn unpack(&self, packed: &Tensor) -> Tensor {
        self.bits(packed).narrow(1, 0, INPUTS as i64)
    }

    /// The helper's inputs from `encode`'s and `encode_hidden`'s bytes.
    pub fn unpack_all(&self, packed: &Tensor, hidden: &Tensor) -> Tensor {
        self.bits(&Tensor::cat(&[packed, hidden], 1))
    }

    /// Hide the moves missing from the legal-move bits.
    pub fn hide_illegal(&self, scores: &Tensor, legal: &Tensor) -> Tensor {
        let ok = legal.unsqueeze(1).bitwise_right_shift(&self.moves).bitwise_and(1i64);
        scores.masked_fill(&ok.eq(0), ILLEGAL)
    }

    /// One move per position: drawn from the network's probabilities, or its
    /// favourite if `greedy`.
    pub fn choose(&self, w: &[Tensor], packed: &[u8], legal: &[i64], greedy: bool) -> Vec<u8> {
        no_grad(|| {
            let scores = self.scores(w, packed, legal);
            best(&if greedy { scores } else { with_noise(&scores) })
        })
    }

    /// For each position, a move drawn from the network's probabilities, and its
    /// favourite.
    pub fn draw(&self, w: &[Tensor], packed: &[u8], legal: &[i64]) -> (Vec<u8>, Vec<u8>) {
        no_grad(|| {
            let scores = self.scores(w, packed, legal);
            (best(&with_noise(&scores)), best(&scores))
        })
    }

    /// Every move's score in each position, `MOVES` for each, illegal moves too.
    pub fn judge(&self, w: &[Tensor], packed: &[u8]) -> Vec<f32> {
        no_grad(|| {
            let scores = self.all_scores(w, packed).view([-1]).to_device(Device::Cpu);
            Vec::<f32>::try_from(scores).expect("scores")
        })
    }

    fn scores(&self, w: &[Tensor], packed: &[u8], legal: &[i64]) -> Tensor {
        self.hide_illegal(&self.all_scores(w, packed), &Tensor::from_slice(legal).to_device(self.device))
    }

    fn all_scores(&self, w: &[Tensor], packed: &[u8]) -> Tensor {
        let x = Tensor::from_slice(packed).view([-1, PACKED as i64]).to_device(self.device);
        forward_play(w, &self.unpack(&x))
    }

    /// A copy for another thread. It uses the same memory.
    pub fn share(&self) -> Io {
        Io { device: self.device, shifts: self.shifts.shallow_clone(), moves: self.moves.shallow_clone() }
    }
}

/// The largest of score + Gumbel noise is a draw from the softmax.
fn with_noise(scores: &Tensor) -> Tensor {
    let mut u = scores.rand_like();
    scores - u.clamp_(1e-9, 1.0 - 1e-7).log_().neg_().log_()
}

/// The move with the highest score in each row.
fn best(scores: &Tensor) -> Vec<u8> {
    let moves = scores.argmax(1, false).to_kind(Kind::Uint8);
    Vec::<u8>::try_from(moves.to_device(Device::Cpu)).expect("moves")
}

/// Load one named tensor from a safetensors file.
pub fn load(path: &Path, name: &str, device: Device) -> Tensor {
    let all = Tensor::read_safetensors(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let found = all.into_iter().find(|(n, _)| n == name);
    found.unwrap_or_else(|| panic!("{path:?} has no {name}")).1.to_device(device)
}

/// Save named tensors, replacing the file in one go.
pub fn save(path: &Path, tensors: &[(&str, &Tensor)]) {
    let cpu: Vec<(&str, Tensor)> = tensors.iter().map(|(n, t)| (*n, t.to_device(Device::Cpu))).collect();
    crate::util::replace_file(path, |tmp| {
        Tensor::write_safetensors(&cpu, tmp).unwrap_or_else(|e| panic!("write {tmp:?}: {e}"))
    });
}
