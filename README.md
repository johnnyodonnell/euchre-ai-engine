# Euchre — AI Engine

Four-player partnership **Euchre** in the browser (React 19 + TypeScript 7 +
Vite 8) with a swappable AI engine. You sit at the bottom with a bot partner
across from you, against two bots, Ada (left) and Boyd (right).

The v1 AI engine is **random**: every bot makes a random legal move. The engine
module exposes a single `bestMove(state)` function, so a trained engine can
replace it later without touching the UI. This is the same pattern as the
sibling `fox-lite-ai-engine`, `chess-ai-engine` and the poker repos.

The bots play instantly. A finished trick stays on the table, the winner
highlighted, until you click anywhere, except while you sit out (your partner
went alone), when the hand plays straight through to its result. **Show cards** (top left, remembered)
turns the bots' cards face up.

## Two table UIs

There are two interchangeable tables, and `App.tsx` renders the one it imports:

```ts
import Table from "./ui/foxlite/Table";   // current: fox-lite's light look
// import Table from "./ui/poker/Table";  // the poker apps' green felt
```

- **fox-lite** (`src/ui/foxlite`, the default) uses `fox-lite-ai-engine`'s light
  look: white cards with thin borders, slate card backs, and the trick in a
  white table box. Partner sits above it, Ada and Boyd at the sides, and you
  below; each bot's name is on the far side of its cards from the table. The
  red dealer button sits in the table box, on the dealer's card slot. The turned-up card, then
  trump and who called it, sits top left; each team's tricks and points sit
  top right. Bid pills show only while bidding. Results appear in a banner over
  the page. It's kept short, to fit more screens.
- **poker** (`src/ui/poker`) uses the 6-max poker app's table: a dark room, an
  oval green felt, name plates with tabs for each seat's bid, and the result
  written on the felt. It's a fixed-size stage that scales to fit the window.

Both take the same props (`src/ui/shared/types.ts`) and share their wording
(`src/ui/shared/labels.ts`). Each UI brings its own page styles and fonts, and
only the imported one is bundled, but `npm run build` type-checks both.

## Running locally

```sh
npm install
npm run dev        # or: ./run-local.sh
```

Then open the printed URL. `npm run build` type-checks and produces a
production build in `dist/`. Desktop browsers only.

## Rules

- **Deck**: 24 cards, 9 to A in each suit. The first dealer is random; the deal
  then passes to the left. Each player gets five cards, and the next card is
  turned up.
- **Round 1**: starting left of the dealer, each player passes or orders it up
  (the dealer picks it up). The dealer takes the card and discards one, unless
  the dealer is sitting out.
- **Round 2**: the card is turned down; each player passes or names one of the
  other three suits. If everyone passes again, the hand is thrown in and the
  next dealer deals (no stick the dealer).
- **Going alone**: whoever makes trump may go alone, choosing it with the bid
  (the **Alone** toggle next to your bid buttons). Their partner sits out.
- **Ranks**: in trump, the right bower (its jack), the left bower (the jack of
  the same colour), then A, K, Q, 10, 9. The left bower counts as a trump for
  everything, following suit included. Other suits run A, K, Q, J, 10, 9.
- **Play**: the player left of the dealer leads the first trick, even when
  someone goes alone; if that player is sitting out, the player across from the
  dealer leads. Follow suit if you can. The highest trump wins, or else the
  highest card of the suit led; the winner leads next.
- **Scoring**: the makers score 1 for 3 or 4 tricks, 2 for all 5, and 4 for all
  5 alone. If they take fewer than 3 they're euchred and the other team scores
  2. The first team to **10** wins.

## Project layout

```
src/
  main.tsx              entry — mounts <App>
  App.tsx               the game hook + the Show cards setting -> <Table>
  engine/
    game.ts             pure Euchre rules — no React, no side effects
    random.ts           the AI — bestMove(state) returns a random legal move
  hooks/
    useGame.ts          holds the state; runs the bots to your next decision
  ui/
    shared/
      types.ts          TableProps, the contract both tables implement
      labels.ts         bid labels, result lines, playable cards, suit symbols
    foxlite/            the fox-lite table (default)
      Table             the page and its three-by-three grid
      app.css           every style: theme, cards, pills, table box, banner
      TrumpBox          the turned-up card while bidding, then trump
      Score             each team's tricks this hand and points
      BotSeat, SeatMeta a bot's cards; a seat's name and bid pill
      TableBox          the trick, the winner highlighted; the dealer button
      Hand, BidBar      your cards (locked when it isn't your turn); bids
      Banner            a hand's result, a thrown-in hand, the game's end
      Card
    poker/              the poker felt table
      Table             scaled stage; composes everything below
      page.css          reset, dark room, fonts
      layout.ts         stage size and every seat/trick/dealer position
      Felt, Seat, Hand, Center, SidePanels, ActionDock, HandResult,
      Card, DealerButton, ShowCards
```

## The engine contract

`hooks/useGame.ts` imports `bestMove` from exactly one engine file. To plug in a
different engine, change that one line:

```ts
import { bestMove } from "../engine/random";   // current
// import { bestMove } from "../engine/<other>";
```

```ts
bestMove(state)   // state: GameState (see engine/game.ts)
                  // -> an Action for state.toAct
```

Actions are `{ type: "pass" }`, `{ type: "order-up", alone }`,
`{ type: "call", suit, alone }`, `{ type: "discard", card }` and
`{ type: "play", card }`. `legalActions(state)` returns exactly what the player
to act may do. The hook `await`s each move, so an async engine (a network in the
browser, a remote service) works too.

The random bot bids in stages, so making trump isn't weighted by how many ways
there are to make it: a coin flip between passing and making trump, then a
random suit (round 2), then a coin flip to go alone. Discards and card plays are
a uniform pick among the legal ones.
