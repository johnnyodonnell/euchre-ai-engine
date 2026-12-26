//! Simple bots.

use std::cmp::Reverse;

use crate::cards::*;
use crate::hand::*;
use crate::rng::Rng;

/// The app's random bot (src/engine/random.ts). It bids in stages, so making
/// trump isn't weighted by how many ways there are to make it: a coin flip
/// between passing and making trump, then a random suit, then a coin flip to
/// go alone. Discards and plays are any legal card.
pub fn random_move(h: &Hand, rng: &mut Rng) -> u8 {
    let coin = |rng: &mut Rng| rng.below(2) == 1;
    match h.phase {
        Phase::Bid1 | Phase::Bid2 if coin(rng) => PASS,
        Phase::Bid1 => ORDER_UP + if coin(rng) { ALONE } else { 0 },
        Phase::Bid2 => ORDER_UP + 1 + rng.below(3) as u8 + if coin(rng) { ALONE } else { 0 },
        _ => rng.pick_bit(h.legal()),
    }
}

// The yardstick: a solid casual player with fixed rules. It's a rewrite of the
// rule-based bot in Euchre Lab (https://github.com/Meskupie/euchre-lab,
// euchre/heuristic.py). MIT License, Copyright (c) 2026 Michael Skupien.

/// Hand strength needed to make trump, and to go alone (with the right bower).
const CALL: f32 = 6.5;
const GO_ALONE: f32 = 11.0;

pub fn yardstick_move(h: &Hand) -> u8 {
    let hand = h.hands[h.to_act as usize];
    match h.phase {
        Phase::Bid1 => {
            let trump = suit(h.upcard);
            let up = 0.8 * trump_value(h.upcard, trump);
            let (held, strength) = if h.to_act == h.dealer {
                let six = hand | 1 << h.upcard;
                let kept = six & !(1 << yardstick_discard(six, trump));
                (kept, hand_strength(kept, trump))
            } else if h.to_act ^ 2 == h.dealer {
                (hand, hand_strength(hand, trump) + up)
            } else {
                (hand, hand_strength(hand, trump) - up)
            };
            bid(ORDER_UP, strength, held, trump)
        }
        Phase::Bid2 => {
            let turned_down = suit(h.upcard);
            let (mut trump, mut best) = (NONE, f32::MIN);
            for t in (0..4).filter(|&t| t != turned_down) {
                let strength = hand_strength(hand, t) + if t == turned_down ^ 1 { 0.3 } else { 0.0 };
                if strength > best {
                    (trump, best) = (t, strength);
                }
            }
            bid(ORDER_UP + (trump ^ turned_down), best, hand, trump)
        }
        Phase::Discard => relative(yardstick_discard(hand, h.trump), h.trump),
        _ => relative(yardstick_card(h), h.trump),
    }
}

fn bid(call: u8, strength: f32, hand: u32, trump: u8) -> u8 {
    if strength >= GO_ALONE && hand >> (trump * 6 + JACK) & 1 == 1 {
        call + ALONE
    } else if strength >= CALL {
        call
    } else {
        PASS
    }
}

fn trump_value(card: u8, trump: u8) -> f32 {
    match rank(card) {
        JACK if suit(card) == trump => 3.0,
        JACK => 2.5,
        r => [1.0, 1.2, 0.0, 1.5, 1.7, 2.0][r as usize],
    }
}

/// Trumps by rank, a point for each other ace, and half a point for each suit
/// it's out of when it has two trumps to use.
fn hand_strength(hand: u32, trump: u8) -> f32 {
    let trumps = hand & suit_mask(trump, trump);
    // Added from the lowest trump up, like the original, so rounding agrees.
    let mut in_order: Vec<u8> = cards(trumps).collect();
    in_order.sort_by_key(|&c| power(c, trump, trump));
    let mut strength: f32 = in_order.iter().map(|&c| trump_value(c, trump)).sum();
    let others = (0..4).filter(|&s| s != trump);
    strength += others.clone().filter(|s| hand >> (s * 6 + ACE) & 1 == 1).count() as f32;
    if in_order.len() >= 2 {
        strength += 0.5 * others.filter(|&s| hand & suit_mask(s, trump) == 0).count() as f32;
    }
    strength
}

/// Side cards sorted by suit: trump's colour first.
fn side_cards(hand: u32, trump: u8) -> Vec<u8> {
    let mut side: Vec<u8> = cards(hand & !suit_mask(trump, trump)).collect();
    side.sort_by_key(|&c| (suit(c) != trump ^ 1, c));
    side
}

/// Throw the lowest side card: a lone one if it can, and an ace only if it must.
fn yardstick_discard(six: u32, trump: u8) -> u8 {
    let side = side_cards(six, trump);
    let lone = |c: &u8| (six & suit_mask(suit(*c), trump)).count_ones() == 1;
    let low = |c: &u8| rank(*c) != ACE;
    let lowest = |keep: &dyn Fn(&u8) -> bool| side.iter().copied().filter(|c| keep(c)).min_by_key(|&c| rank(c));
    lowest(&|c| lone(c) && low(c))
        .or_else(|| lowest(&low))
        .or_else(|| lowest(&|_| true))
        .unwrap_or_else(|| cards(six).min_by_key(|&c| power(c, trump, trump)).unwrap())
}

fn yardstick_card(h: &Hand) -> u8 {
    let (me, trump) = (h.to_act, h.trump);
    let legal = relative_mask(h.legal() as u32, trump);
    let strength = |c: &u8| power(*c, trump, h.led_suit());
    let trumps = legal & suit_mask(trump, trump);
    let side = side_cards(legal, trump);

    if h.on_table == 0 {
        let high = cards(trumps).max_by_key(strength);
        if let Some(high) = high {
            if h.maker == me && trumps.count_ones() >= 2 {
                return high;
            }
            if h.maker == me ^ 2 && h.tricks_played == 0 {
                let bower = rank(high) == JACK;
                return if bower { high } else { cards(trumps).min_by_key(strength).unwrap() };
            }
        }
        if let Some(&ace) = side.iter().find(|&&c| rank(c) == ACE) {
            return ace;
        }
        let in_suit = |c: u8| side.iter().filter(|&&o| suit(o) == suit(c)).count();
        return side.iter().copied().min_by_key(|&c| (in_suit(c), rank(c))).or(high).unwrap();
    }

    let last = h.on_table + 1 == if h.sitting_out == NONE { 4 } else { 3 };
    let winner = h.winning();
    let best = h.trick.cards[winner as usize];
    let trumped = effective_suit(best, trump) == trump;
    let throw_away = || side.iter().copied().min_by_key(|&c| rank(c)).or(cards(trumps).min_by_key(strength)).unwrap();
    if winner == me ^ 2 && (last || trumped || rank(best) == ACE) {
        return throw_away();
    }
    let winners = || cards(legal).filter(|c| strength(c) > strength(&best));
    let cheapest = last || winners().any(|c| trumps >> c & 1 == 1);
    if cheapest { winners().min_by_key(strength) } else { winners().min_by_key(|c| Reverse(strength(c))) }
        .unwrap_or_else(throw_away)
}
