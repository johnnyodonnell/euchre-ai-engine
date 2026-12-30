//! The network, for browsers. It does the same maths as euchre_train's net.rs, on one
//! processor core: 741 inputs -> 4 residual blocks, 512 wide -> a score for each of
//! the 33 moves. The time goes into multiplying matrices, in `kernel`.

use std::arch::wasm32::*;

use euchre_core::encode::{INPUTS, PACKED};
use euchre_core::hand::MOVES;

const WIDTH: usize = 512;
const BLOCKS: usize = 4;
/// Positions that go through the network together, at most.
const TOGETHER: usize = 64;
/// How many of them, and how many outputs, `kernel` works on at once.
const ROWS: usize = 4;
const COLUMNS: usize = 8;

pub struct Net {
    /// The first layer: a row of 512 for each input.
    stem: Vec<f32>,
    stem_bias: Vec<f32>,
    /// Two for each block.
    layers: Vec<(Norm, Linear)>,
    policy: (Norm, Linear),
}

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

/// A layer's weights, in strips of 8 outputs: for each input, its 8 weights.
struct Linear {
    strips: Vec<f32>,
    bias: Vec<f32>,
}

impl Net {
    /// From the file that `euchre export` writes.
    pub fn read(onnx: &[u8]) -> Net {
        let mut weights = weights(onnx).into_iter();
        let mut next = || weights.next().expect("more weights");
        let (matrix, stem_bias) = (next(), next());
        let mut stem = Vec::with_capacity(matrix.len());
        for input in 0..INPUTS {
            stem.extend((0..WIDTH).map(|out| matrix[out * INPUTS + input]));
        }
        let mut layer = || (Norm { gain: next(), bias: next() }, Linear::new(&next(), next()));
        let layers = (0..2 * BLOCKS).map(|_| layer()).collect();
        Net { stem, stem_bias, layers, policy: layer() }
    }

    /// Every move's score in each of these packed positions, 33 floats for each.
    pub fn judge(&self, positions: &[u8]) -> Vec<f32> {
        let mut scores = Vec::with_capacity(positions.len() / PACKED * MOVES);
        for positions in positions.chunks(TOGETHER * PACKED) {
            let count = positions.len() / PACKED;
            let rows = count.next_multiple_of(ROWS);
            let mut x = vec![0.0; rows * WIDTH];
            for (x, position) in x.chunks_exact_mut(WIDTH).zip(positions.chunks_exact(PACKED)) {
                self.first(position, x);
            }
            let (mut a, mut b) = (vec![0.0; rows * WIDTH], vec![0.0; rows * WIDTH]);
            for block in self.layers.chunks_exact(2) {
                let [(norm1, linear1), (norm2, linear2)] = block else { unreachable!() };
                norm1.run(&x, &mut a);
                gelu(&mut a);
                linear1.run(&a, WIDTH, &mut b);
                norm2.run(&b, &mut a);
                gelu(&mut a);
                linear2.run(&a, WIDTH, &mut b);
                x.iter_mut().zip(&b).for_each(|(x, b)| *x += b);
            }
            let (norm, linear) = &self.policy;
            norm.run(&x, &mut a);
            let mut out = vec![0.0; rows * MOVES];
            linear.run(&a, MOVES, &mut out);
            scores.extend(&out[..count * MOVES]);
        }
        scores
    }

    /// The inputs are zeros and ones, so the first layer only adds up rows.
    fn first(&self, position: &[u8], x: &mut [f32]) {
        x.copy_from_slice(&self.stem_bias);
        for i in (0..INPUTS).filter(|i| position[i / 8] >> (i % 8) & 1 == 1) {
            x.iter_mut().zip(&self.stem[i * WIDTH..]).for_each(|(x, w)| *x += w);
        }
    }
}

/// GELU is x times the odds that a normal random number is below x. The odds come from
/// formula 7.1.28 in Abramowitz and Stegun's handbook, which is off by 3e-7 at most.
fn gelu(x: &mut [f32]) {
    const A: [f32; 6] = [0.0705230784, 0.0422820123, 0.0092705272, 0.0001520143, 0.0002765672, 0.0000430638];
    for x in x {
        let size = x.abs();
        let z = size * std::f32::consts::FRAC_1_SQRT_2;
        let p = 1.0 + z * (A[0] + z * (A[1] + z * (A[2] + z * (A[3] + z * (A[4] + z * A[5])))));
        let p2 = p * p;
        let p4 = p2 * p2;
        let p8 = p4 * p4;
        let beyond = 0.5 / (p8 * p8); // the odds of a number above |x|
        *x = if *x > 0.0 { *x } else { 0.0 } - size * beyond;
    }
}

impl Norm {
    /// Give each row a mean of 0 and a spread of 1, then apply the gain and bias.
    fn run(&self, x: &[f32], out: &mut [f32]) {
        for (x, out) in x.chunks_exact(WIDTH).zip(out.chunks_exact_mut(WIDTH)) {
            let mean = sum(x, |x| x) / WIDTH as f32;
            let spread = sum(x, |x| (x - mean) * (x - mean)) / WIDTH as f32;
            let scale = 1.0 / (spread + 1e-5).sqrt();
            for (((out, x), gain), bias) in out.iter_mut().zip(x).zip(&self.gain).zip(&self.bias) {
                *out = (x - mean) * scale * gain + bias;
            }
        }
    }
}

/// Add up f(x), four at a time so that it's quick.
fn sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut sums = [0.0; 4];
    for x in x.chunks_exact(4) {
        for i in 0..4 {
            sums[i] += f(x[i]);
        }
    }
    sums.iter().sum()
}

impl Linear {
    /// From a matrix with a row for each output.
    fn new(matrix: &[f32], mut bias: Vec<f32>) -> Linear {
        let (outputs, inputs) = (bias.len(), matrix.len() / bias.len());
        bias.resize(outputs.next_multiple_of(COLUMNS), 0.0);
        let mut strips = Vec::with_capacity(bias.len() * inputs);
        for strip in (0..bias.len()).step_by(COLUMNS) {
            for input in 0..inputs {
                strips.extend((strip..strip + COLUMNS).map(|out| matrix.get(out * inputs + input).unwrap_or(&0.0)));
            }
        }
        Linear { strips, bias }
    }

    /// Multiply rows of 512 by the matrix, for rows of `outputs`.
    fn run(&self, x: &[f32], outputs: usize, out: &mut [f32]) {
        for (s, strip) in self.strips.chunks_exact(WIDTH * COLUMNS).enumerate() {
            let at = s * COLUMNS;
            let bias = &self.bias[at..at + COLUMNS];
            for (x, out) in x.chunks_exact(ROWS * WIDTH).zip(out.chunks_exact_mut(ROWS * outputs)) {
                let sums = kernel(x, strip, bias);
                for (row, sums) in sums.iter().enumerate() {
                    let n = COLUMNS.min(outputs - at);
                    out[row * outputs + at..][..n].copy_from_slice(&sums[..n]);
                }
            }
        }
    }
}

/// Four rows of x times one strip of weights, plus the bias.
fn kernel(x: &[f32], strip: &[f32], bias: &[f32]) -> [[f32; COLUMNS]; ROWS] {
    assert!(x.len() == ROWS * WIDTH && strip.len() == WIDTH * COLUMNS && bias.len() == COLUMNS);
    let mut out = [[0.0; COLUMNS]; ROWS];
    // Safe because of the lengths above.
    unsafe {
        let load = |p: *const f32| v128_load(p as *const v128);
        let (b0, b1) = (load(bias.as_ptr()), load(bias.as_ptr().add(4)));
        let mut sums = [[b0, b1]; ROWS];
        for i in 0..WIDTH {
            let w = strip.as_ptr().add(i * COLUMNS);
            let (w0, w1) = (load(w), load(w.add(4)));
            for (row, [s0, s1]) in sums.iter_mut().enumerate() {
                let x = v128_load32_splat(x.as_ptr().add(row * WIDTH + i) as *const u32);
                *s0 = multiply_add(x, w0, *s0);
                *s1 = multiply_add(x, w1, *s1);
            }
        }
        for (out, [s0, s1]) in out.iter_mut().zip(sums) {
            v128_store(out.as_mut_ptr() as *mut v128, s0);
            v128_store(out.as_mut_ptr().add(4) as *mut v128, s1);
        }
    }
    out
}

/// a * b + c, in one instruction if the browser has it.
#[inline(always)]
fn multiply_add(a: v128, b: v128, c: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    return f32x4_relaxed_madd(a, b, c);
    #[cfg(not(target_feature = "relaxed-simd"))]
    return f32x4_add(f32x4_mul(a, b), c);
}

/// The weight tensors in an ONNX file, in order. It's a protocol buffer: fields with
/// a number and a type, some with more fields inside (see euchre_train's onnx.rs).
fn weights(onnx: &[u8]) -> Vec<Vec<f32>> {
    const GRAPH: u64 = 7;
    const TENSOR: u64 = 5;
    const RAW_DATA: u64 = 9;
    let graph = fields(onnx, GRAPH).remove(0);
    let floats = |tensor: &[u8]| {
        let raw = fields(tensor, RAW_DATA).remove(0);
        raw.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
    };
    fields(graph, TENSOR).into_iter().map(floats).collect()
}

/// Every field with this number that holds bytes.
fn fields(mut message: &[u8], wanted: u64) -> Vec<&[u8]> {
    fn number(message: &mut &[u8]) -> u64 {
        let mut n = 0;
        for shift in (0..).step_by(7) {
            let (&byte, rest) = message.split_first().expect("the file is cut short");
            *message = rest;
            n |= (byte as u64 & 127) << shift;
            if byte < 128 {
                break;
            }
        }
        n
    }
    let mut found = Vec::new();
    while !message.is_empty() {
        let key = number(&mut message);
        let length = match key & 7 {
            0 => {
                number(&mut message);
                continue;
            }
            1 => 8,
            2 => number(&mut message) as usize,
            _ => 4,
        };
        let (field, rest) = message.split_at(length);
        message = rest;
        if key == wanted << 3 | 2 {
            found.push(field);
        }
    }
    found
}
