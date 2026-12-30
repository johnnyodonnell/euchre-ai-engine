//! The app's bots, compiled to WebAssembly by build_web.sh: the search (euchre_core's
//! search.rs) and the network (net.rs).
//!
//! The app runs this program several times over. The page has one for the search
//! (src/engine/search.ts). For each move:
//!
//!   1. it writes what the bot knows to `room(length)`, in the order that `read` takes
//!      it, and calls `start`
//!   2. as long as any positions are `waiting`, it gets the network's scores for them
//!      (from `positions` on), writes those to `scores`, and calls `answer`
//!   3. `best` is the move, a number below 33 (see euchre_core's hand.rs)
//!
//! Its workers have the others, one for each processor core that the network may use
//! (src/engine/judge.worker.ts). They write the network's file to `room(length)` and
//! call `load`. After that, they write positions there and `judge` them.
//!
//! Only numbers go in and out, so it needs no generated JavaScript.
#![cfg(target_arch = "wasm32")]

mod net;

use std::cell::RefCell;

use euchre_core::encode::PACKED;
use euchre_core::hand::{Hand, Phase, MOVES, PASS};
use euchre_core::search::Search;

use net::Net;

#[derive(Default)]
struct Bot {
    /// What the app writes: a hand, the network's file, or positions.
    bytes: Vec<u8>,
    search: Option<Search>,
    net: Option<Net>,
    /// The network's scores, 33 for each position.
    scores: Vec<f32>,
}

thread_local! {
    static BOT: RefCell<Bot> = RefCell::default();
}

/// Where to write so many bytes.
#[no_mangle]
pub extern "C" fn room(length: usize) -> *mut u8 {
    BOT.with_borrow_mut(|bot| {
        bot.bytes.resize(length, 0);
        bot.bytes.as_mut_ptr()
    })
}

/// Load the network from its file.
#[no_mangle]
pub extern "C" fn load() {
    BOT.with_borrow_mut(|bot| bot.net = Some(Net::read(&std::mem::take(&mut bot.bytes))));
}

/// The network's scores for the positions.
#[no_mangle]
pub extern "C" fn judge() -> *const f32 {
    BOT.with_borrow_mut(|Bot { bytes, net, scores, .. }| {
        *scores = net.as_ref().expect("load first").judge(bytes);
        scores.as_ptr()
    })
}

/// Start on a hand. The bot tries up to so many deals before a card in tricks 2 to 4,
/// or just takes the network's favourite if that's 0. `people` has a bit for each seat
/// where a person plays.
#[no_mangle]
pub extern "C" fn start(deals: usize, people: u32, seed: u32) {
    BOT.with_borrow_mut(|bot| {
        bot.search = Some(Search::new(&read(&bot.bytes), deals, people as u8, seed as u64));
    });
}

fn search<T>(f: impl FnOnce(&mut Search, &mut Vec<f32>) -> T) -> T {
    BOT.with_borrow_mut(|bot| f(bot.search.as_mut().expect("start first"), &mut bot.scores))
}

/// How many positions are waiting for scores. Once there are none, the move is found.
#[no_mangle]
pub extern "C" fn waiting() -> usize {
    search(|search, _| search.batch().len() / PACKED)
}

/// Where they are, 96 bytes each.
#[no_mangle]
pub extern "C" fn positions() -> *const u8 {
    search(|search, _| search.batch().as_ptr())
}

/// Where to write their scores, 33 each.
#[no_mangle]
pub extern "C" fn scores() -> *mut f32 {
    search(|search, scores| {
        scores.resize(search.batch().len() / PACKED * MOVES, 0.0);
        scores.as_mut_ptr()
    })
}

/// The scores are written, so think on.
#[no_mangle]
pub extern "C" fn answer() {
    search(|search, scores| search.answer(scores));
}

/// End the search now, with the deals tried so far.
#[no_mangle]
pub extern "C" fn stop() {
    search(|search, _| search.stop());
}

/// How many deals it has tried.
#[no_mangle]
pub extern "C" fn tried() -> usize {
    search(|search, _| search.tried())
}

/// The move to make.
#[no_mangle]
pub extern "C" fn best() -> u32 {
    search(|search, _| search.best() as u32)
}

/// What the player to act knows about a hand:
///   seat, dealer, upcard, their discard (24 if none), their cards (3 bytes, a bit
///   for each), how many bids were a pass, the bid that made trump (24 if none
///   did yet), then every card played, in order
/// Seats run clockwise from 0, and cards are numbered as in euchre_core's cards.rs.
fn read(bytes: &[u8]) -> Hand {
    let &[seat, dealer, upcard, discard, a, b, c, passes, bid, ref played @ ..] = bytes else {
        panic!("the hand is too short");
    };
    let mut h = Hand::new([0; 4], upcard, dealer);
    for _ in 0..passes {
        h.apply(PASS);
    }
    if bid != PASS {
        h.apply(bid);
    }
    // The dealer has discarded, unless that's the move to find now.
    if h.phase == Phase::Discard && (seat != dealer || !played.is_empty()) {
        h.start_play();
    }
    for &card in played {
        h.play(card);
    }
    assert_eq!(h.to_act, seat, "the player to act");
    h.hands[seat as usize] = u32::from_le_bytes([a, b, c, 0]);
    h.discard = discard;
    h
}
