//! Playing thousands of hands at once: self-play for learning, and matches.

use std::path::Path;
use std::sync::Mutex;

use euchre_core::bots::{random_move, yardstick_move};
use euchre_core::cards::cards;
use euchre_core::encode::{encode, encode_hidden, PACKED};
use euchre_core::hand::*;
use euchre_core::rng::Rng;
use euchre_core::settled::settled_points;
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
    /// With search: whether it tried every legal card here, and the points each
    /// move would have made for the player's team, 33 a decision.
    pub searched: Vec<bool>,
    pub tried: Vec<i8>,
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
/// its probabilities. With `search`, also try every legal card in tricks 2 to 4
/// (see `try_cards`).
pub fn self_play(io: &Io, weights: &[Tensor], n: usize, search: bool, rng: &mut Rng) -> (Decisions, Bidding) {
    let mut hands: Vec<Hand> = (0..n).map(|_| { let d = rng.below(4) as u8; Hand::deal(rng, d) }).collect();
    let mut d = Decisions::default();
    let mut who: Vec<(u32, u8)> = Vec::new();
    let mut live: Vec<u32> = (0..n as u32).collect();
    let mut favourites: Vec<u8> = Vec::new();
    let mut spots: Vec<Spot> = Vec::new();
    loop {
        let from = who.len();
        live.retain(|&i| {
            let h = &mut hands[i as usize];
            let Some(legal) = next_choice(h) else { return false };
            d.packed.extend(encode(h));
            d.hidden.extend(encode_hidden(h));
            d.legal.push(legal as i64);
            if search && h.phase == Phase::Play && h.tricks_played > 0 {
                spots.push(Spot { row: who.len(), table: i as usize, hand: h.clone() });
            }
            who.push((i, h.to_act));
            true
        });
        if live.is_empty() {
            break;
        }
        let (moves, best) = io.draw(weights, &d.packed[from * PACKED..], &d.legal[from..]);
        for (&i, &mv) in live.iter().zip(&moves) {
            hands[i as usize].apply(mv);
        }
        d.moves.extend(moves);
        favourites.extend(best);
    }
    d.results = who.iter().map(|&(i, seat)| hands[i as usize].points_for(seat) as f32 / 4.0).collect();
    if search {
        try_cards(io, weights, &spots, &favourites, &hands, &mut d);
    }
    let mut bidding = Bidding::default();
    hands.iter().for_each(|h| bidding.count(h));
    (d, bidding)
}

/// A decision where the search tries every legal card.
struct Spot {
    /// Its place in `Decisions`, and which hand it's from.
    row: usize,
    table: usize,
    /// The hand before the move.
    hand: Hand,
}

/// Find the points that every legal card makes in these decisions, on the real
/// deal, with everyone playing their favourite cards after it. Nobody sees more
/// than their own cards.
///
/// The card that was played needs no trying. After it, nobody has a choice until
/// the hand's next decision, so it makes what the favourite makes there, or what
/// the hand made if there is none. (In trick 5 everyone has one card left.)
fn try_cards(io: &Io, weights: &[Tensor], spots: &[Spot], favourites: &[u8], hands: &[Hand], d: &mut Decisions) {
    let others = |s: &Spot| (d.legal[s.row] & !(1 << d.moves[s.row])) as u32;
    let mut tries: Vec<Hand> = Vec::new();
    for s in spots {
        for mv in cards(others(s)) {
            tries.push(s.hand.clone());
            tries.last_mut().unwrap().apply(mv);
        }
    }
    play_out(io, weights, &mut tries);

    d.searched = vec![false; d.moves.len()];
    d.tried = vec![0; d.moves.len() * MOVES];
    // Points for seats 0 and 2 if everyone plays favourites from here on.
    let mut from_here: Vec<i8> = hands.iter().map(|h| h.points).collect();
    let mut tries = tries.iter().rev();
    for s in spots.iter().rev() {
        let mut points = [0; MOVES];
        let mut left = others(s);
        while left != 0 {
            let mv = left.ilog2();
            left ^= 1 << mv;
            points[mv as usize] = tries.next().unwrap().points;
        }
        points[d.moves[s.row] as usize] = from_here[s.table];
        from_here[s.table] = points[favourites[s.row] as usize];
        d.searched[s.row] = true;
        let sign = if s.hand.to_act & 1 == 0 { 1 } else { -1 };
        d.tried[s.row * MOVES..][..MOVES].copy_from_slice(&points.map(|p| sign * p));
    }
}

/// Threads that play hands out, and how many positions each sends the GPU at once.
/// 4 to 6 threads with 4,096 to 8,192 positions were all about as fast.
const THREADS: usize = 4;
const BATCH: usize = 8192;

/// Play these hands until their points are settled, everyone making their
/// favourite moves.
fn play_out(io: &Io, weights: &[Tensor], hands: &mut [Hand]) {
    let todo = Mutex::new(hands.iter_mut());
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            let todo = &todo;
            let (io, weights) = (io.share(), weights.iter().map(Tensor::shallow_clone).collect::<Vec<_>>());
            scope.spawn(move || {
                let mut live: Vec<&mut Hand> = Vec::new();
                loop {
                    // New hands take the place of finished ones.
                    live.extend(todo.lock().unwrap().by_ref().take(BATCH - live.len()));
                    if live.is_empty() {
                        return;
                    }
                    let (mut packed, mut legals) = (Vec::new(), Vec::new());
                    live.retain_mut(|h| {
                        let Some(legal) = next_choice(h) else { return false };
                        if let Some(points) = settled_points(h) {
                            h.points = points;
                            return false;
                        }
                        packed.extend(encode(h));
                        legals.push(legal as i64);
                        true
                    });
                    if live.is_empty() {
                        continue;
                    }
                    for (h, mv) in live.iter_mut().zip(io.choose(&weights, &packed, &legals, true)) {
                        h.apply(mv);
                    }
                }
            });
        }
    });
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
