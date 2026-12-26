//! Cards and suits.
//!
//! A card is suit * 6 + rank, with suits 0 spades, 1 clubs, 2 hearts,
//! 3 diamonds (so the same colour is `suit ^ 1`) and ranks 0 to 5 for 9, 10,
//! J, Q, K, A. A set of cards is a 24-bit mask.
//!
//! The network sees suits relative to trump: `suit ^ trump` is 0 for trump, 1
//! for the same colour, 2 and 3 for the others.

pub const FULL: u32 = 0xFF_FFFF;
/// "No card" in a slot that can be empty.
pub const NO_CARD: u8 = 24;
pub const JACK: u8 = 2;
pub const ACE: u8 = 5;

pub fn suit(card: u8) -> u8 {
    card / 6
}

pub fn rank(card: u8) -> u8 {
    card % 6
}

/// The suit a card counts as: the left bower is a trump.
pub fn effective_suit(card: u8, trump: u8) -> u8 {
    if rank(card) == JACK && suit(card) == trump ^ 1 {
        trump
    } else {
        suit(card)
    }
}

/// Every card that counts as suit `s` when `trump` is trump.
pub fn suit_mask(s: u8, trump: u8) -> u32 {
    let left = 1u32 << ((trump ^ 1) * 6 + JACK);
    let m = 0x3F << (s * 6);
    if s == trump {
        m | left
    } else {
        m & !left
    }
}

/// How strongly a card plays: trumps beat the led suit, which beats the rest (0).
pub fn power(card: u8, trump: u8, led: u8) -> u8 {
    let r = rank(card);
    if r == JACK && suit(card) == trump {
        30
    } else if r == JACK && suit(card) == trump ^ 1 {
        29
    } else if suit(card) == trump {
        20 + r
    } else if suit(card) == led {
        1 + r
    } else {
        0
    }
}

/// A card with its suit numbered relative to `base`. Doing it twice undoes it.
pub fn relative(card: u8, base: u8) -> u8 {
    (suit(card) ^ base) * 6 + rank(card)
}

/// A set of cards with its suits numbered relative to `base`.
pub fn relative_mask(m: u32, base: u8) -> u32 {
    const EVEN: u32 = 0x03F03F;
    let m = if base & 1 != 0 { (m & EVEN) << 6 | (m >> 6) & EVEN } else { m };
    if base & 2 != 0 {
        (m << 12 | m >> 12) & FULL
    } else {
        m
    }
}

/// The cards in a set, lowest first.
pub fn cards(mut m: u32) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if m == 0 {
            return None;
        }
        let c = m.trailing_zeros() as u8;
        m &= m - 1;
        Some(c)
    })
}
