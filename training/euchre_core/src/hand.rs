//! One hand of Euchre, from the deal to its points: the same rules as
//! src/engine/game.ts (see its house rules).
//!
//! A move is a number below 33, the network's outputs:
//!   0..24   play or discard a card, its suit relative to trump
//!   24      pass
//!   25      order up            29       order up, going alone
//!   26..29  call suit 1, 2, 3   30..33   the same, going alone
//! Suits are relative to trump, or to the upcard's suit until trump is made.

use crate::cards::*;
use crate::rng::Rng;

pub const MOVES: usize = 33;
pub const PASS: u8 = 24;
pub const ORDER_UP: u8 = 25;
/// Added to a call to go alone.
pub const ALONE: u8 = 4;
/// "No seat" and "no suit".
pub const NONE: u8 = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Bid1,
    Bid2,
    Discard,
    Play,
    Done,
}

#[derive(Clone, Copy, Debug)]
pub struct Trick {
    /// The card each seat played, or NO_CARD.
    pub cards: [u8; 4],
    pub leader: u8,
    pub winner: u8,
}

pub const EMPTY_TRICK: Trick = Trick { cards: [NO_CARD; 4], leader: NONE, winner: NONE };

#[derive(Clone, Debug)]
pub struct Hand {
    pub phase: Phase,
    pub hands: [u32; 4],
    pub upcard: u8,
    pub dealer: u8,
    /// The seat to act.
    pub to_act: u8,
    /// Bids so far; it stays at the winning bid's turn once trump is made.
    pub turn: u8,
    pub trump: u8,
    pub maker: u8,
    pub alone: bool,
    pub sitting_out: u8,
    /// The dealer took the upcard.
    pub picked_up: bool,
    pub discard: u8,
    /// The trick on the table.
    pub trick: Trick,
    /// Cards on the table.
    pub on_table: u8,
    /// Finished tricks.
    pub past: [Trick; 5],
    pub tricks_played: u8,
    pub tricks_won: [u8; 2],
    /// Every card each seat has played this hand.
    pub played: [u32; 4],
    /// Suits each seat has shown it's out of (a bit per suit).
    pub voids: [u8; 4],
    /// Points for seats 0 and 2 once the hand is over; negative if the others score.
    pub points: i8,
}

impl Hand {
    pub fn new(hands: [u32; 4], upcard: u8, dealer: u8) -> Hand {
        Hand {
            phase: Phase::Bid1,
            hands,
            upcard,
            dealer,
            to_act: (dealer + 1) & 3,
            turn: 0,
            trump: NONE,
            maker: NONE,
            alone: false,
            sitting_out: NONE,
            picked_up: false,
            discard: NO_CARD,
            trick: EMPTY_TRICK,
            on_table: 0,
            past: [EMPTY_TRICK; 5],
            tricks_played: 0,
            tricks_won: [0; 2],
            played: [0; 4],
            voids: [0; 4],
            points: 0,
        }
    }

    pub fn deal(rng: &mut Rng, dealer: u8) -> Hand {
        let mut deck: [u8; 24] = std::array::from_fn(|i| i as u8);
        for i in 0..21 {
            deck.swap(i, i + rng.below(24 - i as u32) as usize);
        }
        let hands = std::array::from_fn(|s| deck[s * 5..s * 5 + 5].iter().fold(0, |m, &c| m | 1 << c));
        Hand::new(hands, deck[20], dealer)
    }

    /// The suit that relative suits are counted from.
    pub fn base_suit(&self) -> u8 {
        if self.trump == NONE {
            suit(self.upcard)
        } else {
            self.trump
        }
    }

    /// Nobody made trump.
    pub fn thrown_in(&self) -> bool {
        self.phase == Phase::Done && self.maker == NONE
    }

    /// The legal moves, one bit each.
    pub fn legal(&self) -> u64 {
        let hand = self.hands[self.to_act as usize & 3];
        match self.phase {
            Phase::Bid1 => 1 << PASS | 1 << ORDER_UP | 1 << (ORDER_UP + ALONE),
            Phase::Bid2 => 1 << PASS | 0b111 << (ORDER_UP + 1) | 0b111 << (ORDER_UP + 1 + ALONE),
            Phase::Discard => relative_mask(hand, self.trump) as u64,
            Phase::Play => {
                let led = self.led_suit();
                let follow = if led == NONE { 0 } else { hand & suit_mask(led, self.trump) };
                relative_mask(if follow != 0 { follow } else { hand }, self.trump) as u64
            }
            Phase::Done => 0,
        }
    }

    /// The suit led to the trick on the table.
    pub fn led_suit(&self) -> u8 {
        if self.on_table == 0 {
            NONE
        } else {
            effective_suit(self.trick.cards[self.trick.leader as usize], self.trump)
        }
    }

    /// Make a legal move for the seat to act.
    pub fn apply(&mut self, mv: u8) {
        debug_assert!(self.legal() >> mv & 1 == 1);
        let seat = self.to_act as usize;
        match self.phase {
            Phase::Bid1 | Phase::Bid2 if mv == PASS => {
                self.turn += 1;
                self.to_act = (self.to_act + 1) & 3;
                match self.turn {
                    4 => self.phase = Phase::Bid2,
                    8 => self.phase = Phase::Done,
                    _ => {}
                }
            }
            Phase::Bid1 | Phase::Bid2 => {
                self.alone = mv >= ORDER_UP + ALONE;
                self.trump = suit(self.upcard) ^ ((mv - ORDER_UP) & 3);
                self.maker = self.to_act;
                if self.alone {
                    self.sitting_out = self.maker ^ 2;
                }
                if self.phase == Phase::Bid1 && self.dealer != self.sitting_out {
                    self.hands[self.dealer as usize] |= 1 << self.upcard;
                    self.picked_up = true;
                    self.phase = Phase::Discard;
                    self.to_act = self.dealer;
                } else {
                    self.start_play();
                }
            }
            Phase::Discard => {
                self.discard = relative(mv, self.trump);
                self.hands[seat] &= !(1 << self.discard);
                self.start_play();
            }
            Phase::Play => self.play(relative(mv, self.trump)),
            Phase::Done => unreachable!("the hand is over"),
        }
    }

    /// Make forced moves until there's a choice, and give the legal moves there.
    /// None once the hand is over.
    pub fn next_choice(&mut self) -> Option<u64> {
        loop {
            let legal = self.legal();
            match legal.count_ones() {
                0 => return None,
                1 => self.apply(legal.trailing_zeros() as u8),
                _ => return Some(legal),
            }
        }
    }

    /// The discard is done, and the first trick starts. On its own, this is for a
    /// discard that we didn't see.
    pub fn start_play(&mut self) {
        self.phase = Phase::Play;
        self.lead(self.left_of(self.dealer));
    }

    fn lead(&mut self, seat: u8) {
        self.to_act = seat;
        self.trick = Trick { leader: seat, ..EMPTY_TRICK };
        self.on_table = 0;
    }

    /// How many are playing: 4, or 3 when someone goes alone.
    pub fn players(&self) -> u8 {
        if self.sitting_out == NONE { 4 } else { 3 }
    }

    /// The next seat that's playing.
    pub fn left_of(&self, seat: u8) -> u8 {
        let next = (seat + 1) & 3;
        if next == self.sitting_out {
            (next + 1) & 3
        } else {
            next
        }
    }

    /// The seat to act plays this card. We needn't have known that they held it.
    pub fn play(&mut self, card: u8) {
        let seat = self.to_act as usize;
        let led = self.led_suit();
        if led != NONE && effective_suit(card, self.trump) != led {
            self.voids[seat] |= 1 << led;
        }
        self.hands[seat] &= !(1 << card);
        self.played[seat] |= 1 << card;
        self.trick.cards[seat] = card;
        self.on_table += 1;
        if self.on_table < self.players() {
            self.to_act = self.left_of(self.to_act);
            return;
        }
        let winner = self.winning();
        self.trick.winner = winner;
        self.past[self.tricks_played as usize] = self.trick;
        self.tricks_played += 1;
        self.tricks_won[winner as usize & 1] += 1;
        self.lead(winner);
        if self.tricks_played == 5 {
            self.phase = Phase::Done;
            self.points = self.points_for_tricks(self.tricks_won[self.maker as usize & 1]);
        }
    }

    /// Points for seats 0 and 2 if the makers win this many tricks.
    pub fn points_for_tricks(&self, makers: u8) -> i8 {
        let points = match makers {
            5 => if self.alone { 4 } else { 2 },
            3 | 4 => 1,
            _ => -2,
        };
        if self.maker & 1 == 0 { points } else { -points }
    }

    /// The seat winning the trick on the table.
    pub fn winning(&self) -> u8 {
        let led = self.led_suit();
        (0..4u8)
            .filter(|&s| self.trick.cards[s as usize] != NO_CARD)
            .max_by_key(|&s| power(self.trick.cards[s as usize], self.trump, led))
            .expect("a card on the table")
    }

    /// Points for `seat`'s team.
    pub fn points_for(&self, seat: u8) -> i8 {
        if seat & 1 == 0 {
            self.points
        } else {
            -self.points
        }
    }
}
