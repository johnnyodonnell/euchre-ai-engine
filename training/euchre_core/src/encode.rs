//! What the network sees: 741 yes/no inputs, only what the player to act can
//! know. The app's src/engine/encode.ts must match this exactly.
//!
//! Seats are relative to the player (0 me, 1 left, 2 partner, 3 right). Suits
//! are relative to trump, or to the upcard's suit until trump is made.
//!
//!   0    phase: bid 1, bid 2, discard, play
//!   4    dealer
//!   8    my hand
//!   32   upcard
//!   56   the upcard: still up, picked up, or out of play
//!   59   bidding turn (the winning bid's, once trump is made)
//!   67   maker
//!   71   alone
//!   72   my discard, as dealer
//!   96   finished tricks 1 to 4: cards by seat (4 x 24), leader, winner
//!   512  the trick on the table: cards from left, partner, right
//!   584  its leader
//!   588  suit led
//!   592  cards each seat has played
//!   688  suits left, partner and right are out of
//!   700  cards I haven't seen
//!   724  tricks won by my team (0 to 5), then by theirs
//!   736  trick number

use crate::cards::*;
use crate::hand::*;

pub const INPUTS: usize = 741;
/// The inputs packed one per bit, lowest bit first.
pub const PACKED: usize = 96;

/// What the training helper sees as well (see `encode_hidden`), packed.
pub const HIDDEN: usize = 12;

struct Bits([u64; PACKED / 8]);

impl Bits {
    fn put(&mut self, at: usize, bits: u64) {
        let (word, shift) = (at / 64, at % 64);
        self.0[word] |= bits << shift;
        if shift > 0 && word + 1 < self.0.len() {
            self.0[word + 1] |= bits >> (64 - shift);
        }
    }

    fn one(&mut self, at: usize, i: u8) {
        self.put(at + i as usize, 1);
    }
}

pub fn encode(h: &Hand) -> [u8; PACKED] {
    let mut b = Bits([0; PACKED / 8]);
    let me = h.to_act;
    let base = h.base_suit();
    let seat = |s: u8| s.wrapping_sub(me) & 3;
    let set = |m: u32| relative_mask(m, base) as u64;
    let card = |c: u8| if c == NO_CARD { 0 } else { 1u64 << relative(c, base) };
    let at_seat = |i: u8| (me + i) as usize & 3;

    b.one(0, h.phase as u8);
    b.one(4, seat(h.dealer));
    let mine = h.hands[me as usize];
    b.put(8, set(mine));
    b.put(32, card(h.upcard));
    let fate = if h.phase == Phase::Bid1 { 0 } else if h.picked_up { 1 } else { 2 };
    b.one(56, fate);
    b.one(59, h.turn);
    if h.maker != NONE {
        b.one(67, seat(h.maker));
    }
    b.put(71, h.alone as u64);
    let my_discard = if me == h.dealer { h.discard } else { NO_CARD };
    b.put(72, card(my_discard));

    if h.phase == Phase::Play {
        for (t, trick) in h.past[..h.tricks_played as usize].iter().enumerate() {
            let at = 96 + 104 * t;
            for i in 0..4 {
                b.put(at + 24 * i as usize, card(trick.cards[at_seat(i)]));
            }
            b.one(at + 96, seat(trick.leader));
            b.one(at + 100, seat(trick.winner));
        }
        for i in 1..4 {
            b.put(512 + 24 * (i as usize - 1), card(h.trick.cards[at_seat(i)]));
            for s in 0..4 {
                if h.voids[at_seat(i)] >> s & 1 == 1 {
                    b.one(688 + 4 * (i as usize - 1), s ^ base);
                }
            }
        }
        b.one(584, seat(h.trick.leader));
        if h.on_table > 0 {
            b.one(588, h.led_suit() ^ base);
        }
        for i in 0..4 {
            b.put(592 + 24 * i as usize, set(h.played[at_seat(i)]));
        }
        b.one(736, h.tricks_played);
    }

    // The upcard counts as unseen only while another player may hold it.
    let mut seen = mine | h.played.iter().fold(0, |a, p| a | p);
    if my_discard != NO_CARD {
        seen |= 1 << my_discard;
    }
    if fate != 1 {
        seen |= 1 << h.upcard;
    }
    b.put(700, set(FULL & !seen));
    b.one(724, h.tricks_won[me as usize & 1]);
    b.one(730, h.tricks_won[me as usize & 1 ^ 1]);

    let mut out = [0; PACKED];
    for (o, w) in out.chunks_exact_mut(8).zip(b.0) {
        o.copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// What the player can't see: the hands of left, partner and right, then the
/// dealer's discard (4 x 24). Only the training helper gets this.
pub fn encode_hidden(h: &Hand) -> [u8; HIDDEN] {
    let base = h.base_suit();
    let mut out = [0; HIDDEN];
    let mut put = |i: usize, cards: u32| {
        out[3 * i..3 * i + 3].copy_from_slice(&relative_mask(cards, base).to_le_bytes()[..3]);
    };
    for i in 1..4 {
        put(i - 1, h.hands[(h.to_act as usize + i) & 3]);
    }
    put(3, if h.discard == NO_CARD { 0 } else { 1 << h.discard });
    out
}
