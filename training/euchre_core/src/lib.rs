//! Euchre for the trainer and for the app's bots: the rules (a port of
//! src/engine/game.ts), what the network sees, looking ahead before a card,
//! simple bots, and when a hand is settled.

pub mod bots;
pub mod cards;
pub mod encode;
pub mod hand;
pub mod rng;
pub mod search;
pub mod settled;
