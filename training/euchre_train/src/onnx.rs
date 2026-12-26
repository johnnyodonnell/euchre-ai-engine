//! Writes the network as an ONNX file for the browser. The app only needs the
//! move scores, so the value head is left out.
//!
//! ONNX files are protocol buffers. The field numbers below are from onnx.proto.

use std::path::Path;

use euchre_core::encode::INPUTS;
use euchre_core::hand::MOVES;
use tch::Tensor;

use crate::net::{pieces, Which, POLICY};

const FLOAT: i64 = 1;

#[derive(Default)]
struct Message(Vec<u8>);

impl Message {
    fn varint(&mut self, mut x: u64) {
        while x > 127 {
            self.0.push(x as u8 | 128);
            x >>= 7;
        }
        self.0.push(x as u8);
    }

    fn int(mut self, field: u64, x: i64) -> Message {
        self.varint(field << 3);
        self.varint(x as u64);
        self
    }

    fn float(mut self, field: u64, x: f32) -> Message {
        self.varint(field << 3 | 5);
        self.0.extend(x.to_le_bytes());
        self
    }

    fn bytes(mut self, field: u64, b: &[u8]) -> Message {
        self.varint(field << 3 | 2);
        self.varint(b.len() as u64);
        self.0.extend(b);
        self
    }

    fn text(self, field: u64, s: &str) -> Message {
        self.bytes(field, s.as_bytes())
    }

    fn message(self, field: u64, m: Message) -> Message {
        self.bytes(field, &m.0)
    }
}

/// The graph so far. Each layer returns the name of its output.
struct Graph {
    weights: Vec<Tensor>,
    message: Message,
}

impl Graph {
    fn node(&mut self, op: &str, inputs: &[&str], out: &str, attributes: Vec<Message>) -> String {
        let node = inputs.iter().fold(Message::default(), |m, i| m.text(1, i)).text(2, out).text(4, op);
        let node = attributes.into_iter().fold(node, |m, a| m.message(5, a));
        self.message = std::mem::take(&mut self.message).message(1, node);
        out.into()
    }

    /// Store weight tensor `i` and return its name.
    fn weight(&mut self, i: usize) -> String {
        let t = &self.weights[i];
        let name = format!("w{i}");
        let data: Vec<f32> = Vec::try_from(t.reshape([-1])).expect("weights");
        let raw: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        let m = t.size().iter().fold(Message::default(), |m, &d| m.int(1, d));
        let m = m.int(2, FLOAT).text(8, &name).bytes(9, &raw);
        self.message = std::mem::take(&mut self.message).message(5, m);
        name
    }

    fn linear(&mut self, i: usize, x: &str, out: &str) -> String {
        let (w, b) = (self.weight(i), self.weight(i + 1));
        let transposed = Message::default().text(1, "transB").int(3, 1).int(20, 2);
        self.node("Gemm", &[x, &w, &b], out, vec![transposed])
    }

    fn norm(&mut self, i: usize, x: &str) -> String {
        let (g, b) = (self.weight(i), self.weight(i + 1));
        let axis = Message::default().text(1, "axis").int(3, -1).int(20, 2);
        let epsilon = Message::default().text(1, "epsilon").float(2, 1e-5).int(20, 1);
        self.node("LayerNormalization", &[x, &g, &b], &format!("norm{i}"), vec![axis, epsilon])
    }

    fn norm_gelu_linear(&mut self, i: usize, x: &str) -> String {
        let h = self.norm(i, x);
        let h = self.node("Gelu", &[&h], &format!("gelu{i}"), vec![]);
        self.linear(i + 2, &h, &format!("linear{i}"))
    }
}

/// A float matrix with any number of rows.
fn port(name: &str, width: usize) -> Message {
    let shape = Message::default()
        .message(1, Message::default().text(2, "batch"))
        .message(1, Message::default().int(1, width as i64));
    let tensor = Message::default().int(1, FLOAT).message(2, shape);
    Message::default().text(1, name).message(2, Message::default().message(1, tensor))
}

/// Input: `input` [batch, 741]. Output: `policy` [batch, 33], before hiding illegal moves.
pub fn write(flat: &Tensor, path: &Path) {
    let mut g = Graph { weights: pieces(&flat.to_device(tch::Device::Cpu), Which::Player), message: Message::default() };
    let mut x = g.linear(0, "input", "stem");
    for i in (2..POLICY).step_by(8) {
        let h = g.norm_gelu_linear(i, &x);
        let h = g.norm_gelu_linear(i + 4, &h);
        x = g.node("Add", &[&x, &h], &format!("block{i}"), vec![]);
    }
    let h = g.norm(POLICY, &x);
    g.linear(POLICY + 2, &h, "policy");
    let graph = g.message.text(2, "euchre").message(11, port("input", INPUTS)).message(12, port("policy", MOVES));
    let opset = Message::default().text(1, "").int(2, 20);
    let model = Message::default().int(1, 9).text(2, "euchre-ai-engine").message(7, graph).message(8, opset);
    std::fs::write(path, &model.0).unwrap_or_else(|e| panic!("write {path:?}: {e}"));
}
