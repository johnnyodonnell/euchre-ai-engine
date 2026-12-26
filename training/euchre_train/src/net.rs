//! The network: 741 inputs -> 4 residual blocks, 512 wide -> a score for each
//! of the 33 moves, and the points it expects (divided by 4) for the player's
//! team.
//!
//! All the weights live in one flat 32-bit tensor. The maths runs in 16-bit
//! (bfloat16), on a copy made with `cast`.

use std::path::Path;

use euchre_core::encode::{INPUTS, PACKED};
use euchre_core::hand::MOVES;
use tch::{no_grad, Device, Kind, Tensor};

pub const WIDTH: i64 = 512;
pub const BLOCKS: usize = 4;
pub const VALUE_WIDTH: i64 = 256;
/// Hides illegal moves.
const ILLEGAL: f64 = -1e9;

/// Every weight tensor, in order: a linear layer is its matrix then its bias, a
/// layer norm its gain then its bias.
///   stem linear; per block: norm, linear, norm, linear; policy: norm, linear;
///   value: norm, linear, linear
fn shapes() -> Vec<Vec<i64>> {
    let norm = || vec![vec![WIDTH], vec![WIDTH]];
    let linear = |i: i64, o: i64| vec![vec![o, i], vec![o]];
    let mut s = linear(INPUTS as i64, WIDTH);
    for _ in 0..2 * BLOCKS {
        s.extend(norm());
        s.extend(linear(WIDTH, WIDTH));
    }
    s.extend(norm());
    s.extend(linear(WIDTH, MOVES as i64));
    s.extend(norm());
    s.extend(linear(WIDTH, VALUE_WIDTH));
    s.extend(linear(VALUE_WIDTH, 1));
    s
}

/// Where the policy head starts in `shapes`.
pub const POLICY: usize = 2 + 8 * BLOCKS;

/// The pieces of a flat weight tensor.
pub fn pieces(flat: &Tensor) -> Vec<Tensor> {
    let mut at = 0;
    shapes()
        .iter()
        .map(|shape| {
            let n = shape.iter().product::<i64>();
            at += n;
            flat.narrow(0, at - n, n).view(shape.as_slice())
        })
        .collect()
}

pub fn weight_count() -> i64 {
    shapes().iter().map(|s| s.iter().product::<i64>()).sum()
}

/// Fresh random weights.
pub fn init(device: Device) -> Tensor {
    let flat = Tensor::zeros([weight_count()], (Kind::Float, device));
    let all = pieces(&flat);
    for (i, mut t) in all.into_iter().enumerate() {
        let size = t.size();
        if let [_, inputs] = size[..] {
            // The move scores start near zero, so every legal move is about as likely.
            let r = 1.0 / (inputs as f64).sqrt() * if i == POLICY + 2 { 0.01 } else { 1.0 };
            let _ = t.uniform_(-r, r);
        } else if is_gain(i) {
            let _ = t.fill_(1.0);
        }
    }
    flat
}

fn is_gain(i: usize) -> bool {
    let in_blocks = (2..POLICY).contains(&i) && (i - 2) % 4 == 0;
    in_blocks || i == POLICY || i == POLICY + 4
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

/// Move scores and expected result, for learning.
pub fn forward(w: &[Tensor], x: &Tensor) -> (Tensor, Tensor) {
    let mut x = linear(w, 0, x);
    for i in (2..POLICY).step_by(8) {
        let h = linear(w, i + 2, &norm(w, i, &x).gelu("none"));
        x = &x + linear(w, i + 6, &norm(w, i + 4, &h).gelu("none"));
    }
    let policy = linear(w, POLICY + 2, &norm(w, POLICY, &x));
    let value = linear(w, POLICY + 6, &norm(w, POLICY + 4, &x)).gelu("none");
    let value = linear(w, POLICY + 8, &value).squeeze_dim(-1);
    (policy.to_kind(Kind::Float), value.to_kind(Kind::Float).tanh())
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
    bits: Tensor,
    moves: Tensor,
}

impl Io {
    pub fn new(device: Device) -> Io {
        let bits: Vec<f32> = (0..256 * 8).map(|i| ((i / 8) >> (i % 8) & 1) as f32).collect();
        Io {
            device,
            bits: Tensor::from_slice(&bits).view([256, 8]).to_device(device).to_kind(Kind::BFloat16),
            moves: Tensor::arange(MOVES as i64, (Kind::Int64, device)),
        }
    }

    /// [n, 96] packed bytes -> [n, 741] zeros and ones.
    pub fn unpack(&self, packed: &Tensor) -> Tensor {
        let n = packed.size()[0];
        Tensor::embedding(&self.bits, &packed.to_kind(Kind::Int), -1, false, false)
            .view([n, PACKED as i64 * 8])
            .narrow(1, 0, INPUTS as i64)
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
            let n = legal.len() as i64;
            let x = Tensor::from_slice(packed).view([n, PACKED as i64]).to_device(self.device);
            let mut scores = forward_play(w, &self.unpack(&x));
            if !greedy {
                // The largest of score + Gumbel noise is a draw from the softmax.
                let mut u = Tensor::rand([n, MOVES as i64], (Kind::Float, self.device));
                let _ = scores.g_sub_(&u.clamp_(1e-9, 1.0 - 1e-7).log_().neg_().log_());
            }
            let legal = Tensor::from_slice(legal).to_device(self.device);
            let best = self.hide_illegal(&scores, &legal).argmax(1, false).to_kind(Kind::Uint8);
            Vec::<u8>::try_from(best.to_device(Device::Cpu)).expect("moves")
        })
    }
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
