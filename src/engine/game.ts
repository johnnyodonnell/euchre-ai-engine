// Pure rules for four-player partnership Euchre (North American). No React, no
// DOM: every function takes a state and returns a new one.
//
//   createGame()             -> a new game with the first hand dealt
//   legalActions(state)      -> what state.toAct may do now
//   applyAction(state, act)  -> one bid, discard or card play
//   collectTrick(state)      -> after a finished trick (the UI waits for a click)
//   nextHand(state)          -> deal the next hand after a result
//
// Seats run clockwise from the human at the bottom: 0 You, 1 Ada (left),
// 2 Partner (top), 3 Boyd (right). Seats 0 and 2 are team 0; 1 and 3 team 1.
//
// House rules:
// - 24 cards (9 to A); five each; the next card is turned up.
// - Round 1, from the dealer's left: pass or order it up. The dealer takes the
//   card and discards one, unless the dealer is sitting out.
// - Round 2: pass or name a suit other than the turned-down one. If everyone
//   passes again the hand is thrown in and the next dealer deals (no stick the
//   dealer).
// - Whoever makes trump may go alone, said with the bid; their partner sits out.
// - The player left of the dealer leads, even when someone goes alone. If that
//   player is sitting out, the player across from the dealer leads.
// - Makers: 1 point for 3 or 4 tricks, 2 for all 5, 4 for all 5 alone.
//   Euchred makers give the other team 2. First team to 10 wins.

export type Suit = "s" | "h" | "d" | "c";
export type Rank = 9 | 10 | 11 | 12 | 13 | 14; // 11 J, 12 Q, 13 K, 14 A

export interface Card {
  suit: Suit;
  rank: Rank;
  id: string; // e.g. "Jh"
}

export const SUITS: Suit[] = ["s", "h", "c", "d"];
const RANKS: Rank[] = [9, 10, 11, 12, 13, 14];
export const SUIT_NAMES: Record<Suit, string> = {
  s: "Spades",
  h: "Hearts",
  d: "Diamonds",
  c: "Clubs",
};

export const SEATS = 4;
export const HUMAN = 0;
export const NAMES = ["You", "Ada", "Partner", "Boyd"];
export const TEAM_NAMES = ["You and Partner", "Ada and Boyd"];
export const TARGET_SCORE = 10;
export const TRICKS_PER_HAND = 5;

export type Team = 0 | 1;
export const teamOf = (seat: number): Team => (seat % 2) as Team;
export const partnerOf = (seat: number): number => (seat + 2) % SEATS;
const leftOf = (seat: number): number => (seat + 1) % SEATS;

// phase drives the UI:
//   'bid1'       — round 1: state.toAct passes or orders the upcard up
//   'discard'    — the dealer picked up and must discard one card
//   'bid2'       — round 2: state.toAct passes or names a suit
//   'play'       — state.toAct plays a card
//   'trick-done' — a finished trick is on the table; collectTrick() goes on
//   'hand-over'  — the hand is scored; nextHand() deals the next one
//   'thrown-in'  — everyone passed twice; nextHand() deals the next one
//   'match-over' — a team reached 10
export type Phase =
  | "bid1"
  | "discard"
  | "bid2"
  | "play"
  | "trick-done"
  | "hand-over"
  | "thrown-in"
  | "match-over";

export type Action =
  | { type: "pass" }
  | { type: "order-up"; alone: boolean }
  | { type: "call"; suit: Suit; alone: boolean }
  | { type: "discard"; card: Card }
  | { type: "play"; card: Card };

// A seat's latest bid this hand (shown on its tab).
export type Bid =
  | { kind: "pass" }
  | { kind: "order-up"; alone: boolean }
  | { kind: "call"; suit: Suit; alone: boolean };

export interface Play {
  seat: number;
  card: Card;
}

// A finished trick. Its first play is the lead.
export interface Trick {
  plays: Play[];
  winner: number;
}

export interface HandResult {
  makers: Team;
  makerSeat: number;
  alone: boolean;
  makerTricks: number;
  scoringTeam: Team;
  points: number;
}

export interface GameState {
  phase: Phase;
  handNumber: number;
  dealer: number;
  hands: Card[][]; // by seat
  upcard: Card;
  toAct: number; // -1 when no one is to act
  bids: (Bid | null)[]; // by seat
  trump: Suit | null;
  maker: number | null;
  alone: boolean;
  sittingOut: number | null;
  leader: number; // who led (or leads) the current trick
  trick: Play[]; // the current trick, in play order
  trickWinner: number | null; // set while phase is 'trick-done'
  tricksWon: [number, number]; // by team, this hand
  tricksPlayed: number;
  tricks: Trick[]; // finished tricks this hand, for the bots to count cards
  discard: Card | null; // what the dealer threw; only the dealer may look
  score: [number, number]; // by team, this game
  result: HandResult | null; // the last scored hand
}

// --- cards ------------------------------------------------------------------

function createDeck(): Card[] {
  const deck: Card[] = [];
  for (const suit of SUITS) {
    for (const rank of RANKS) deck.push({ suit, rank, id: cardId(rank, suit) });
  }
  return deck;
}

const RANK_LABELS: Record<Rank, string> = { 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K", 14: "A" };

export function rankLabel(rank: Rank): string {
  return RANK_LABELS[rank];
}

function cardId(rank: Rank, suit: Suit): string {
  return `${RANK_LABELS[rank]}${suit}`;
}

function shuffle<T>(xs: T[]): T[] {
  const a = xs.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// The other suit of the same colour.
export function sameColor(suit: Suit): Suit {
  return ({ s: "c", c: "s", h: "d", d: "h" } as const)[suit];
}

export function isRightBower(card: Card, trump: Suit): boolean {
  return card.rank === 11 && card.suit === trump;
}

export function isLeftBower(card: Card, trump: Suit): boolean {
  return card.rank === 11 && card.suit === sameColor(trump);
}

// The suit a card belongs to for following suit: the left bower is a trump.
export function effectiveSuit(card: Card, trump: Suit | null): Suit {
  if (trump && isLeftBower(card, trump)) return trump;
  return card.suit;
}

// How strongly a card plays in a trick: any trump beats any card of the led
// suit, which beats anything else (0).
function trickPower(card: Card, trump: Suit, led: Suit): number {
  if (isRightBower(card, trump)) return 200;
  if (isLeftBower(card, trump)) return 199;
  const suit = effectiveSuit(card, trump);
  if (suit === trump) return 100 + card.rank;
  if (suit === led) return card.rank;
  return 0;
}

// The order a hand is shown in, left to right: hearts, spades, diamonds, clubs.
const HAND_ORDER: Suit[] = ["h", "s", "d", "c"];

// Sorted by suit in HAND_ORDER, highest first within each suit. Once trump is
// made, the left bower sorts with trump (the suit it counts as), and the
// bowers lead the trump suit.
export function sortHand(hand: Card[], trump: Suit | null): Card[] {
  return hand.slice().sort((a, b) => {
    const sa = HAND_ORDER.indexOf(effectiveSuit(a, trump));
    const sb = HAND_ORDER.indexOf(effectiveSuit(b, trump));
    if (sa !== sb) return sa - sb;
    if (trump) {
      const led = effectiveSuit(a, trump);
      return trickPower(b, trump, led) - trickPower(a, trump, led);
    }
    return b.rank - a.rank;
  });
}

// --- dealing ----------------------------------------------------------------

function deal(dealer: number, score: [number, number], handNumber: number): GameState {
  const deck = shuffle(createDeck());
  const hands: Card[][] = [];
  for (let s = 0; s < SEATS; s++) hands.push(sortHand(deck.slice(s * 5, s * 5 + 5), null));
  return {
    phase: "bid1",
    handNumber,
    dealer,
    hands,
    upcard: deck[20],
    toAct: leftOf(dealer),
    bids: [null, null, null, null],
    trump: null,
    maker: null,
    alone: false,
    sittingOut: null,
    leader: leftOf(dealer),
    trick: [],
    trickWinner: null,
    tricksWon: [0, 0],
    tricksPlayed: 0,
    tricks: [],
    discard: null,
    score,
    result: null,
  };
}

export function createGame(): GameState {
  return deal(Math.floor(Math.random() * SEATS), [0, 0], 1);
}

// Deal the next hand (after 'hand-over' or 'thrown-in'): the deal passes left.
export function nextHand(state: GameState): GameState {
  if (state.phase !== "hand-over" && state.phase !== "thrown-in") return state;
  return deal(leftOf(state.dealer), state.score, state.handNumber + 1);
}

// --- legal actions ----------------------------------------------------------

function legalCards(state: GameState): Card[] {
  const hand = state.hands[state.toAct];
  if (state.trick.length === 0 || !state.trump) return hand;
  const led = effectiveSuit(state.trick[0].card, state.trump);
  const follow = hand.filter((c) => effectiveSuit(c, state.trump) === led);
  return follow.length > 0 ? follow : hand;
}

export function legalActions(state: GameState): Action[] {
  switch (state.phase) {
    case "bid1":
      return [
        { type: "pass" },
        { type: "order-up", alone: false },
        { type: "order-up", alone: true },
      ];
    case "bid2": {
      const actions: Action[] = [{ type: "pass" }];
      for (const suit of SUITS) {
        if (suit === state.upcard.suit) continue;
        actions.push({ type: "call", suit, alone: false }, { type: "call", suit, alone: true });
      }
      return actions;
    }
    case "discard":
      return state.hands[state.toAct].map((card) => ({ type: "discard", card }));
    case "play":
      return legalCards(state).map((card) => ({ type: "play", card }));
    default:
      return [];
  }
}

function sameAction(a: Action, b: Action): boolean {
  if (a.type !== b.type) return false;
  switch (a.type) {
    case "pass":
      return true;
    case "order-up":
      return a.alone === (b as typeof a).alone;
    case "call":
      return a.suit === (b as typeof a).suit && a.alone === (b as typeof a).alone;
    case "discard":
    case "play":
      return a.card.id === (b as typeof a).card.id;
  }
}

export function isLegal(state: GameState, action: Action): boolean {
  return legalActions(state).some((a) => sameAction(a, action));
}

// --- transitions ------------------------------------------------------------

function withBid(state: GameState, bid: Bid): (Bid | null)[] {
  return state.bids.map((b, seat) => (seat === state.toAct ? bid : b));
}

// Trump is made: set the makers, and either have the dealer pick up (round 1)
// or go straight to play.
function makeTrump(state: GameState, suit: Suit, alone: boolean, bid: Bid, pickUp: boolean): GameState {
  const maker = state.toAct;
  const sittingOut = alone ? partnerOf(maker) : null;
  const made: GameState = {
    ...state,
    bids: withBid(state, bid),
    trump: suit,
    maker,
    alone,
    sittingOut,
    hands: state.hands.map((h) => sortHand(h, suit)),
  };
  if (pickUp && state.dealer !== sittingOut) {
    const hands = made.hands.slice();
    hands[state.dealer] = sortHand([...hands[state.dealer], state.upcard], suit);
    return { ...made, hands, phase: "discard", toAct: state.dealer };
  }
  return startPlay(made);
}

function startPlay(state: GameState): GameState {
  let leader = leftOf(state.dealer);
  if (leader === state.sittingOut) leader = leftOf(leader);
  // Only the maker's bid stays on the tabs once play starts.
  const bids = state.bids.map((b, seat) => (seat === state.maker ? b : null));
  return { ...state, bids, phase: "play", leader, toAct: leader, trick: [] };
}

function nextActive(state: GameState, seat: number): number {
  const next = leftOf(seat);
  return next === state.sittingOut ? leftOf(next) : next;
}

// Apply one action by state.toAct. Illegal actions are ignored (the state is
// returned unchanged).
export function applyAction(state: GameState, action: Action): GameState {
  if (!isLegal(state, action)) return state;
  const seat = state.toAct;

  switch (action.type) {
    case "pass": {
      const bids = withBid(state, { kind: "pass" });
      if (seat !== state.dealer) return { ...state, bids, toAct: leftOf(seat) };
      if (state.phase === "bid1") return { ...state, bids, phase: "bid2", toAct: leftOf(seat) };
      return { ...state, bids, phase: "thrown-in", toAct: -1 };
    }

    case "order-up":
      return makeTrump(state, state.upcard.suit, action.alone, { kind: "order-up", alone: action.alone }, true);

    case "call":
      return makeTrump(state, action.suit, action.alone, { kind: "call", suit: action.suit, alone: action.alone }, false);

    case "discard": {
      const hands = state.hands.slice();
      hands[seat] = hands[seat].filter((c) => c.id !== action.card.id);
      return startPlay({ ...state, hands, discard: action.card });
    }

    case "play": {
      const hands = state.hands.slice();
      hands[seat] = hands[seat].filter((c) => c.id !== action.card.id);
      const trick = [...state.trick, { seat, card: action.card }];
      const size = state.sittingOut === null ? 4 : 3;
      if (trick.length < size) {
        return { ...state, hands, trick, toAct: nextActive(state, seat) };
      }
      const trump = state.trump!;
      const led = effectiveSuit(trick[0].card, trump);
      let best = trick[0];
      for (const p of trick) {
        if (trickPower(p.card, trump, led) > trickPower(best.card, trump, led)) best = p;
      }
      const tricksWon: [number, number] = [...state.tricksWon];
      tricksWon[teamOf(best.seat)]++;
      return {
        ...state,
        hands,
        trick,
        trickWinner: best.seat,
        leader: best.seat,
        tricksWon,
        tricksPlayed: state.tricksPlayed + 1,
        tricks: [...state.tricks, { plays: trick, winner: best.seat }],
        phase: "trick-done",
        toAct: -1,
      };
    }
  }
}

// Clear the finished trick: the winner leads the next one, or after the fifth
// the hand is scored.
export function collectTrick(state: GameState): GameState {
  if (state.phase !== "trick-done") return state;
  const cleared = { ...state, trick: [], trickWinner: null };
  if (state.tricksPlayed < TRICKS_PER_HAND) {
    return { ...cleared, phase: "play", toAct: state.leader };
  }

  const makers = teamOf(state.maker!);
  const makerTricks = state.tricksWon[makers];
  let scoringTeam: Team = makers;
  let points: number;
  if (makerTricks === TRICKS_PER_HAND) points = state.alone ? 4 : 2;
  else if (makerTricks >= 3) points = 1;
  else {
    scoringTeam = (1 - makers) as Team;
    points = 2;
  }
  const score: [number, number] = [...state.score];
  score[scoringTeam] += points;
  const result: HandResult = {
    makers,
    makerSeat: state.maker!,
    alone: state.alone,
    makerTricks,
    scoringTeam,
    points,
  };
  const over = score[scoringTeam] >= TARGET_SCORE;
  return { ...cleared, score, result, phase: over ? "match-over" : "hand-over", toAct: -1 };
}

// The winning team, once phase is 'match-over'. Only one team scores per hand,
// so there's never a tie.
export function matchWinner(state: GameState): Team | null {
  if (state.phase !== "match-over") return null;
  return state.score[0] >= TARGET_SCORE ? 0 : 1;
}
