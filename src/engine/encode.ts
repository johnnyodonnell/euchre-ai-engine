// What the network sees and how its moves are numbered. This must match the
// trainer exactly: training/euchre_core/src/encode.rs lists the 741 inputs, and
// hand.rs the 33 moves.
//
// Everything is from the view of the player to act (state.toAct), and only uses
// what that player can know: its own hand, its own discard as dealer, and what
// everyone has seen. Seats are numbered from the player, clockwise. Suits are
// numbered from trump, or from the upcard's suit until trump is made.

import { SEATS, TRICKS_PER_HAND, effectiveSuit, teamOf } from "./game";
import type { Action, Card, GameState, Play, Suit } from "./game";

export const INPUTS = 741;

const DECK = 24;
// Suits of the same colour are numbers 0 and 1, or 2 and 3.
const SUIT_NUMBER: Record<Suit, number> = { s: 0, c: 1, h: 2, d: 3 };

const PASS = 24;
const ORDER_UP = 25; // plus the suit's number to call it
const ALONE = 4; // added to a call

const baseSuit = (state: GameState): number => SUIT_NUMBER[state.trump ?? state.upcard.suit];
const cardNumber = (card: Card, base: number): number =>
  (SUIT_NUMBER[card.suit] ^ base) * 6 + card.rank - 9;

// The network's output for an action.
export function moveNumber(state: GameState, action: Action): number {
  const base = baseSuit(state);
  switch (action.type) {
    case "pass":
      return PASS;
    case "order-up":
      return ORDER_UP + (action.alone ? ALONE : 0);
    case "call":
      return ORDER_UP + (SUIT_NUMBER[action.suit] ^ base) + (action.alone ? ALONE : 0);
    case "discard":
    case "play":
      return cardNumber(action.card, base);
  }
}

export function encode(state: GameState): Float32Array {
  const x = new Float32Array(INPUTS);
  const { trump, maker, dealer, phase } = state;
  const me = state.toAct;
  const base = baseSuit(state);
  const seat = (s: number): number => (s - me + SEATS) % SEATS;
  const card = (at: number, c: Card): void => {
    x[at + cardNumber(c, base)] = 1;
  };

  x[["bid1", "bid2", "discard", "play"].indexOf(phase)] = 1;
  x[4 + seat(dealer)] = 1;
  const hand = state.hands[me];
  for (const c of hand) card(8, c);
  card(32, state.upcard);

  // Only round 1 can make the upcard's suit trump.
  const orderedUp = trump === state.upcard.suit;
  const pickedUp = orderedUp && dealer !== state.sittingOut;
  x[56 + (phase === "bid1" ? 0 : pickedUp ? 1 : 2)] = 1;
  // The bidding turn: the winning bid's, once trump is made.
  const round2 = trump === null ? phase === "bid2" : !orderedUp;
  x[59 + ((maker ?? me) - dealer - 1 + SEATS) % SEATS + (round2 ? SEATS : 0)] = 1;
  if (maker !== null) x[67 + seat(maker)] = 1;
  if (state.alone) x[71] = 1;
  const myDiscard = me === dealer ? state.discard : null;
  if (myDiscard) card(72, myDiscard);

  const unseen = new Set(Array.from({ length: DECK }, (_, i) => i));
  const seen = (c: Card): void => void unseen.delete(cardNumber(c, base));
  hand.forEach(seen);
  if (myDiscard) seen(myDiscard);
  if (!pickedUp) seen(state.upcard);

  if (phase === "play" && trump) {
    const played = (plays: Play[]): void => {
      for (const p of plays) {
        const s = seat(p.seat);
        card(592 + DECK * s, p.card);
        seen(p.card);
        const led = effectiveSuit(plays[0].card, trump);
        if (s > 0 && effectiveSuit(p.card, trump) !== led) {
          x[688 + 4 * (s - 1) + (SUIT_NUMBER[led] ^ base)] = 1;
        }
      }
    };
    state.tricks.forEach(({ plays, winner }, t) => {
      const at = 96 + 104 * t;
      for (const p of plays) card(at + DECK * seat(p.seat), p.card);
      x[at + 96 + seat(plays[0].seat)] = 1;
      x[at + 100 + seat(winner)] = 1;
      played(plays);
    });
    for (const p of state.trick) card(512 + DECK * (seat(p.seat) - 1), p.card);
    played(state.trick);
    x[584 + seat(state.leader)] = 1;
    if (state.trick.length > 0) {
      x[588 + (SUIT_NUMBER[effectiveSuit(state.trick[0].card, trump)] ^ base)] = 1;
    }
    x[736 + state.tricksPlayed] = 1;
  }

  for (const c of unseen) x[700 + c] = 1;
  const mine = teamOf(me);
  x[724 + state.tricksWon[mine]] = 1;
  x[724 + TRICKS_PER_HAND + 1 + state.tricksWon[1 - mine]] = 1;
  return x;
}
