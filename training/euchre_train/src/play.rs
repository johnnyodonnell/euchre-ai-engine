//! Playing thousands of hands at once: self-play for learning, and matches.

use std::path::Path;

use euchre_core::bots::{random_move, yardstick_move};
use euchre_core::encode::{encode, encode_hidden, PACKED};
use euchre_core::hand::*;
use euchre_core::rng::Rng;
use tch::Tensor;

use crate::net::{self, Io, Which};

/// Every decision in a batch of hands. Forced moves are left out.
#[derive(Default)]
pub struct Decisions {
    pub packed: Vec<u8>,
    /// What the player couldn't see, for the helper.
    pub hidden: Vec<u8>,
    /// Legal moves, one bit each.
    pub legal: Vec<i64>,
    pub moves: Vec<u8>,
    /// The points the player's team went on to get, divided by 4.
    pub results: Vec<f32>,
}

/// How the bidding went.
#[derive(Clone, Copy, Default)]
pub struct Bidding {
    pub hands: u64,
    pub thrown_in: u64,
    pub alone: u64,
    pub made: u64,
}

impl Bidding {
    fn count(&mut self, h: &Hand) {
        self.hands += 1;
        self.thrown_in += h.thrown_in() as u64;
        self.alone += h.alone as u64;
        self.made += (h.maker != NONE && h.points_for(h.maker) > 0) as u64;
    }

    pub fn add(&mut self, o: &Bidding) {
        self.hands += o.hands;
        self.thrown_in += o.thrown_in;
        self.alone += o.alone;
        self.made += o.made;
    }
}

impl std::fmt::Display for Bidding {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        write!(
            f,
            "thrown in {:.2}%, alone {:.1}%, calls made {:.1}%",
            pct(self.thrown_in, self.hands),
            pct(self.alone, self.hands),
            pct(self.made, self.hands - self.thrown_in)
        )
    }
}

/// Play `n` new hands with the network in every seat, drawing each move from
/// its probabilities.
pub fn self_play(io: &Io, weights: &[Tensor], n: usize, rng: &mut Rng) -> (Decisions, Bidding) {
    let mut hands: Vec<Hand> = (0..n).map(|_| { let d = rng.below(4) as u8; Hand::deal(rng, d) }).collect();
    let mut d = Decisions::default();
    let mut who: Vec<(u32, u8)> = Vec::new();
    let mut live: Vec<u32> = (0..n as u32).collect();
    loop {
        let from = who.len();
        live.retain(|&i| {
            let h = &mut hands[i as usize];
            let Some(legal) = next_choice(h) else { return false };
            d.packed.extend(encode(h));
            d.hidden.extend(encode_hidden(h));
            d.legal.push(legal as i64);
            who.push((i, h.to_act));
            true
        });
        if live.is_empty() {
            break;
        }
        let moves = io.choose(weights, &d.packed[from * PACKED..], &d.legal[from..], false);
        for (&i, &mv) in live.iter().zip(&moves) {
            hands[i as usize].apply(mv);
        }
        d.moves.extend(moves);
    }
    d.results = who.iter().map(|&(i, seat)| hands[i as usize].points_for(seat) as f32 / 4.0).collect();
    let mut bidding = Bidding::default();
    hands.iter().for_each(|h| bidding.count(h));
    (d, bidding)
}

/// Make forced moves until there's a choice. None once the hand is over.
fn next_choice(h: &mut Hand) -> Option<u64> {
    loop {
        let legal = h.legal();
        match legal.count_ones() {
            0 => return None,
            1 => h.apply(legal.trailing_zeros() as u8),
            _ => return Some(legal),
        }
    }
}

/// Something that can sit at the table.
pub enum Player {
    Random,
    /// A solid casual player with fixed rules.
    Yardstick,
    /// A network's weights, ready for the maths. It always plays its favourite move.
    Net(Vec<Tensor>),
}

impl Player {
    /// `random`, `yardstick`, or a saved network: its averaged weights, or its latest ones
    /// with `:raw` after the path (checkpoints only).
    pub fn load(name: &str, io: &Io) -> Player {
        match name {
            "random" => return Player::Random,
            "yardstick" => return Player::Yardstick,
            _ => {}
        }
        let (path, which) = match name.strip_suffix(":raw") {
            Some(p) => (p, "weights"),
            None => (name, "average"),
        };
        Player::Net(net::cast(&net::pieces(&net::load(Path::new(path), which, io.device), Which::Player)))
    }
}

/// Points that win a game.
const TARGET: i32 = 10;
/// A game this long is stopped: a poor network can pass every hand, and then
/// nobody ever scores. The leader wins, or on a tie whichever team sits first,
/// which is fair because each pair of games swaps the teams.
const MAX_DEALS: u64 = 100;
/// Games under way at once.
const TABLES: usize = 20_000;

struct Game {
    hand: Hand,
    /// Team a's points, then team b's.
    score: [i32; 2],
    /// The seat where team a's first player sits.
    shift: u8,
    deals: u64,
    seed: u64,
}

impl Game {
    /// Games come in pairs with the same deals and the teams swapped.
    fn new(seed: u64, id: usize) -> Game {
        let seed = Rng::new(seed ^ ((id / 2) as u64) << 20).next();
        let mut g = Game { hand: Hand::deal(&mut Rng::new(0), 0), score: [0; 2], shift: (id % 2) as u8, deals: 0, seed };
        g.deal();
        g
    }

    /// The deck depends only on the pair and the hand's number.
    fn deal(&mut self) {
        let dealer = (self.seed.wrapping_add(self.deals) & 3) as u8;
        self.hand = Hand::deal(&mut Rng::new(self.seed.wrapping_add(self.deals << 2)), dealer);
        self.deals += 1;
    }

    /// Which of the four players is to act: a's two, then b's two.
    fn player(&self) -> usize {
        let place = (self.hand.to_act + 4 - self.shift) & 3;
        [0, 2, 1, 3][place as usize]
    }
}

/// Play `games` games to 10 between two teams of two, and count team a's wins.
pub fn play_match(io: &Io, a: [&Player; 2], b: [&Player; 2], games: usize, seed: u64) -> usize {
    let players = [a[0], a[1], b[0], b[1]];
    // Seats that share a network share its batches.
    let same = |x: &Player, y: &Player| std::ptr::eq(x, y);
    let group: [usize; 4] = std::array::from_fn(|i| (0..=i).find(|&j| same(players[j], players[i])).unwrap());
    let mut rng = Rng::new(!seed);
    let mut wins = 0;
    let mut next = 0;
    let mut tables: Vec<Game> = Vec::new();
    loop {
        while tables.len() < TABLES && next < games {
            tables.push(Game::new(seed, next));
            next += 1;
        }
        if tables.is_empty() {
            return wins;
        }
        let mut packed: [Vec<u8>; 4] = Default::default();
        let mut legals: [Vec<i64>; 4] = Default::default();
        let mut waiting: [Vec<usize>; 4] = Default::default();
        let mut i = 0;
        'table: while i < tables.len() {
            let g = &mut tables[i];
            loop {
                let Some(legal) = next_choice(&mut g.hand) else {
                    let points = g.hand.points_for(g.shift) as i32;
                    g.score[(points < 0) as usize] += points.abs();
                    let [ours, theirs] = g.score;
                    if ours.max(theirs) >= TARGET || g.deals >= MAX_DEALS {
                        wins += (ours > theirs || ours == theirs && g.shift == 0) as usize;
                        tables.swap_remove(i);
                        continue 'table;
                    }
                    g.deal();
                    continue;
                };
                let p = g.player();
                match players[p] {
                    Player::Random => g.hand.apply(random_move(&g.hand, &mut rng)),
                    Player::Yardstick => g.hand.apply(yardstick_move(&g.hand)),
                    Player::Net(_) => {
                        packed[group[p]].extend(encode(&g.hand));
                        legals[group[p]].push(legal as i64);
                        waiting[group[p]].push(i);
                        break;
                    }
                }
            }
            i += 1;
        }
        for p in 0..4 {
            if let (Player::Net(w), false) = (players[p], waiting[p].is_empty()) {
                let moves = io.choose(w, &packed[p], &legals[p], true);
                for (&i, mv) in waiting[p].iter().zip(moves) {
                    tables[i].hand.apply(mv);
                }
            }
        }
    }
}
