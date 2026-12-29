//! Are a hand's points settled, whatever anyone plays from here on? When training
//! with search, that's true for almost two thirds of the positions in the
//! play-outs, and asking the network for a move there would be a waste.

use crate::cards::{relative_mask, JACK};
use crate::hand::{Hand, Phase};

/// Give up after trying this many cards. Few settled hands need more.
const LIMIT: u32 = 100;

/// The points for seats 0 and 2, if the cards still to be played can't change
/// them. It looks at everyone's cards.
pub fn settled_points(h: &Hand) -> Option<i8> {
    if h.phase != Phase::Play {
        return None;
    }
    let mut search = Search { hand: h, points: None, left: LIMIT };
    if search.all_same(Rest::of(h)) { search.points } else { None }
}

struct Search<'a> {
    hand: &'a Hand,
    /// What every way to play the hand has made so far.
    points: Option<i8>,
    /// How many more cards it may try.
    left: u32,
}

impl Search<'_> {
    /// Whether every way to play the rest makes the same points.
    fn all_same(&mut self, r: Rest) -> bool {
        if r.led == 0 {
            let (sure, makers) = (r.sure_tricks(), self.hand.maker as usize & 1);
            let points = self.hand.points_for_tricks(sure[makers]);
            if points == self.hand.points_for_tricks(5 - sure[makers ^ 1]) {
                return *self.points.get_or_insert(points) == points;
            }
        }
        let mine = r.hands[r.to_act as usize];
        let others = r.hands.iter().fold(r.best, |all, hand| all | hand) & !mine;
        let follow = mine & r.led;
        let mut legal = if follow != 0 { follow } else { mine };
        let mut last = 0u32;
        while legal != 0 {
            let card = legal & legal.wrapping_neg(); // the lowest
            legal ^= card;
            // Two cards of a suit are as good as one if nobody else has one between them.
            let twin = last & suit_of(card) != 0 && others & (card - last) == 0;
            last = card;
            if twin {
                continue;
            }
            if self.left == 0 {
                return false;
            }
            self.left -= 1;
            if !self.all_same(r.play(card, self.hand)) {
                return false;
            }
        }
        true
    }
}

/// The rest of a hand, with cards that are quick to compare: a byte for each suit,
/// trump's at the top with both bowers in it, and stronger cards higher. So a
/// larger card wins if it's a trump or follows suit.
#[derive(Clone, Copy)]
struct Rest {
    hands: [u32; 4],
    to_act: u8,
    /// Cards still to come in this trick.
    to_come: u8,
    /// The suit led (its byte), or 0.
    led: u32,
    /// The winning card on the table, and its seat.
    best: u32,
    winner: u8,
    won: [u8; 2],
}

const TRUMPS: u32 = 0xFF << 24;

/// A set of cards as `Rest` keeps them.
fn by_strength(cards: u32, trump: u8) -> u32 {
    const J: u32 = 1 << JACK;
    let m = relative_mask(cards, trump);
    let [trumps, same_colour, third, fourth] = [0, 6, 12, 18].map(|at| m >> at & 0x3F);
    let bowers = (same_colour & J) << 4 | (trumps & J) << 5;
    (trumps & !J | bowers) << 24 | (same_colour & !J) << 16 | third << 8 | fourth
}

fn suit_of(card: u32) -> u32 {
    0xFF << (card.ilog2() & !7)
}

impl Rest {
    fn of(h: &Hand) -> Rest {
        let card = |seat: u8| by_strength(1 << h.trick.cards[seat as usize], h.trump);
        let mut r = Rest {
            hands: h.hands.map(|hand| by_strength(hand, h.trump)),
            to_act: h.to_act,
            to_come: h.players() - h.on_table,
            led: 0,
            best: 0,
            winner: 0,
            won: h.tricks_won,
        };
        if let Some(hand) = r.hands.get_mut(h.sitting_out as usize) {
            *hand = 0;
        }
        if h.on_table > 0 {
            r.led = suit_of(card(h.trick.leader));
            r.winner = h.winning();
            r.best = card(r.winner);
        }
        r
    }

    /// Between tricks: what each team is sure to win in all.
    fn sure_tricks(&self) -> [u8; 2] {
        let mut sure = self.won;
        if sure[0] + sure[1] == 4 {
            // Everyone has one card left, so the last trick plays itself.
            let can_win = suit_of(self.hands[self.to_act as usize]) | TRUMPS;
            let winner = (0..4).max_by_key(|&seat| self.hands[seat] & can_win).unwrap();
            sure[winner & 1] += 1;
            return sure;
        }
        // A trump higher than any that the other players hold is a sure trick.
        let all = self.hands.iter().fold(0, |all, hand| all | hand);
        for (seat, hand) in self.hands.iter().enumerate() {
            let others = all & !hand | 1 << 23; // at least the bit below the trumps
            let up_to_theirs = u32::MAX >> others.leading_zeros();
            sure[seat & 1] += (hand & !up_to_theirs).count_ones() as u8;
        }
        sure
    }

    fn play(mut self, card: u32, h: &Hand) -> Rest {
        self.hands[self.to_act as usize] ^= card;
        if self.led == 0 {
            self.led = suit_of(card);
        }
        if card > self.best && card & (self.led | TRUMPS) != 0 {
            (self.best, self.winner) = (card, self.to_act);
        }
        self.to_come -= 1;
        if self.to_come > 0 {
            self.to_act = h.left_of(self.to_act);
            return self;
        }
        self.won[self.winner as usize & 1] += 1;
        Rest { to_act: self.winner, to_come: h.players(), led: 0, best: 0, ..self }
    }
}
