// The v1 AI engine: a random legal move.
//
// Contract — the same shape as fox-lite-ai-engine's and the poker repos'
// random engines:
//   bestMove(state) -> an Action for state.toAct
// Caller must only invoke when a bot is to act (phase 'bid1', 'bid2',
// 'discard' or 'play').
//
// Bids are chosen in stages, so making trump isn't weighted by how many ways
// there are to make it: a coin flip between passing and making trump, then a
// random suit (round 2), then a coin flip to go alone. Discards and card plays
// are a uniform pick among the legal ones.

import { SUITS, legalActions } from "./game";
import type { Action, GameState } from "./game";

function pick<T>(xs: T[]): T {
  return xs[Math.floor(Math.random() * xs.length)];
}
const coin = (): boolean => Math.random() < 0.5;

export function bestMove(state: GameState): Action {
  switch (state.phase) {
    case "bid1":
      return coin() ? { type: "pass" } : { type: "order-up", alone: coin() };
    case "bid2": {
      if (coin()) return { type: "pass" };
      const suit = pick(SUITS.filter((s) => s !== state.upcard.suit));
      return { type: "call", suit, alone: coin() };
    }
    default:
      return pick(legalActions(state));
  }
}
