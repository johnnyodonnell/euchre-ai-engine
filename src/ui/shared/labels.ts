// What the table UIs say, shared so every UI says the same thing.

import {
  HUMAN,
  NAMES,
  SUIT_NAMES,
  TEAM_NAMES,
  TRICKS_PER_HAND,
  legalActions,
  matchWinner,
} from "../../engine/game";
import type { Bid, GameState, Suit } from "../../engine/game";

const SUIT_SYMBOLS: Record<Suit, string> = { h: "♥", d: "♦", c: "♣", s: "♠" };

export function suitSymbol(suit: Suit): string {
  return SUIT_SYMBOLS[suit];
}

export const isRed = (suit: Suit): boolean => suit === "h" || suit === "d";

// A seat's bid tab or pill: its latest bid this hand, or that it sits out.
// kind: 'muted' (a pass, sitting out), 'made' (made trump), 'alone'.
export function bidLabel(
  bid: Bid | null,
  isDealer: boolean,
  sittingOut: boolean,
): { text: string; kind: "muted" | "made" | "alone" } | null {
  if (sittingOut) return { text: "Sitting out", kind: "muted" };
  if (!bid) return null;
  if (bid.kind === "pass") return { text: "Pass", kind: "muted" };
  const made =
    bid.kind === "order-up"
      ? isDealer
        ? "Pick it up"
        : "Order up"
      : `${suitSymbol(bid.suit)} ${SUIT_NAMES[bid.suit]}`;
  return bid.alone ? { text: `${made} · Alone`, kind: "alone" } : { text: made, kind: "made" };
}

// Who made trump, e.g. "Ada called it alone".
export function makerLine(maker: number, alone: boolean): string {
  return `${NAMES[maker]} called it${alone ? " alone" : ""}`;
}

// What a scored hand came to, without the points, e.g. "Ada and Boyd are
// euchred" or "Partner takes all 5 alone".
export function resultHeadline(state: GameState): string {
  const r = state.result!;
  const makers = r.alone ? NAMES[r.makerSeat] : TEAM_NAMES[r.makers];
  const plural = !r.alone || r.makerSeat === HUMAN;
  if (r.scoringTeam !== r.makers) return `${makers} ${plural ? "are" : "is"} euchred`;
  const take = plural ? "take" : "takes";
  const tricks =
    r.makerTricks === TRICKS_PER_HAND
      ? `all ${TRICKS_PER_HAND}${r.alone ? " alone" : ""}`
      : `${r.makerTricks} tricks`;
  return `${makers} ${take} ${tricks}`;
}

// The same with the points, e.g. "Ada and Boyd are euchred: You and Partner +2".
export function resultLine(state: GameState): string {
  const r = state.result!;
  const headline = resultHeadline(state);
  return r.scoringTeam !== r.makers
    ? `${headline}: ${TEAM_NAMES[r.scoringTeam]} +${r.points}`
    : `${headline}: +${r.points}`;
}

// e.g. "Ada and Boyd win 10–7", once the game is over.
export function gameOverLine(state: GameState): string | null {
  const winner = matchWinner(state);
  if (winner === null) return null;
  const [a, b] = winner === 0 ? state.score : [state.score[1], state.score[0]];
  return `${TEAM_NAMES[winner]} win ${a}–${b}`;
}

// The bot that's choosing a move, if any. Both tables show a <ThinkBar> next to it.
// While you sit out, a finished trick stays in sight as its winner thinks.
export function thinkingSeat(state: GameState, busy: boolean): number | null {
  return busy ? (state.trickWinner ?? state.toAct) : null;
}

// The ids of your cards you can click now: one to play, or (as the dealer who
// picked up) one to discard. Null when it isn't your turn, which locks your hand.
export function playableIds(state: GameState, busy: boolean): Set<string> | null {
  const yourTurn =
    !busy && state.toAct === HUMAN && (state.phase === "play" || state.phase === "discard");
  if (!yourTurn) return null;
  return new Set(
    legalActions(state).flatMap((a) => (a.type === "play" || a.type === "discard" ? [a.card.id] : [])),
  );
}
