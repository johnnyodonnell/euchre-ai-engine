# Euchre — AI Engine

Four-player partnership **Euchre** in the browser (React 19 + TypeScript 7 +
Vite 8). You sit at the bottom with a bot partner across from you, against two
bots, Ada (left) and Boyd (right).

All three bots are the same neural network, which learned Euchre by playing
itself (see [training/](training/README.md)). From the second trick on, they also
look ahead before they play a card: they guess the hidden cards up to 1,000 times,
play every guess out, and pick the card that does best. It all runs in the
browser, and each bot sees only what a player in its seat could.

The app gets every bot move from one function, `bestMove(state)`, so another
engine can take over without touching the UI. This is the same pattern as the
sibling `fox-lite-ai-engine`, `chess-ai-engine` and the poker repos.

Bids and the first trick are instant. After that, a card takes up to 2 seconds,
and a bar shows which bot is thinking. A finished trick stays on the table, the
winner highlighted, until you click anywhere. While you sit out (your partner went
alone), the hand plays itself, and each trick stays until the next card is led.
The bots' cards are always face down.

## How strong are the bots?

We measure them against a "yardstick", a rule-based bot that plays like a solid
casual player. Games are to 10, and each deal is played twice with the teams
swapped.

| Team | Wins in 100 games against two yardsticks |
| --- | --- |
| Random legal moves | 0.04 |
| The best bot we made from rules and a table of bids | 69.0 |
| The same bot, testing each card on 100 guesses at the hidden cards | 75.1 |
| The network alone | 77.0 |
| **The network, looking ahead (in this app)** | **77.2** |
| A cheat that sees everyone's cards during play | 86.3 |

The margin of error is about 0.3, but 0.7 for the rule-based bot that guesses and
0.4 for this app's bots. Random and the yardstick are in `training/euchre_core`;
the other three comparison bots were throwaway programs and aren't in this repo.

Against each other, the differences are clearer:

| Match | Wins in 100 games |
| --- | --- |
| The network against the old one (in the app until December 30, 2026) | 50.7 |
| The network, looking ahead, against the network alone | 52.1 |
| The network, looking ahead, against the old one | 51.7 |

The first match was 4 million games (± 0.05), and the other two were 40,000 each
(± 0.5).

Looking ahead helps most against players who play like the network, because the bots
guess the hidden cards from what the network would have done. Against a casual player,
we couldn't measure a difference.

In the app, you're one of the four players:

- With a yardstick in your seat and bots in the other three, your team wins 36.2 in
  100, or 36.5 (± 0.9) when the bots look ahead.
- With random moves from your seat instead, it wins 4.4, or 4.1 (± 0.4).
- With a yardstick as its partner, a bot wins 66.2 in 100 against two yardsticks, or
  66.7 (± 0.9) if it looks ahead.

The network trained for 55 hours. This is how saved copies did along the way,
without looking ahead:

| Training time | Wins in 100 games against the old network | Against the yardstick |
| --- | --- | --- |
| 5 minutes | 1.0 | 0.1 |
| 10 minutes | 23.8 | 53.8 |
| 15 minutes | 40.8 | 73.4 |
| 1 hour | 47.0 | 76.9 |
| 5 hours | 49.7 | 76.8 |
| 14 hours | 50.3 | 76.9 |
| 54.5 hours (in the app) | 50.7 | 77.0 |

What we learned along the way:

- After the first hour, the copies kept getting better at beating each other but
  not at beating the yardstick.
- Beating random play says little. Any decent bot wins about 99.9 of those games
  in 100, so the training compares its copies with each other.
- Luck limits every bot. Even the cheat loses 14 games in 100.
- Good Euchre means going alone a lot. In training, the network does it on 22%
  of hands and makes 80% of its calls. It lets about 1 hand in 10,000 be thrown
  in.
- The network learned from looking ahead too, on the real cards. That made it a
  little stronger, even when it plays without looking ahead (see
  [training/](training/README.md#learning-with-search)).
- The bots don't look at the score, so they play the same at 9–9 as at 0–0.
  `notes.txt` has ideas for changing that.

The yardstick is a rewrite of the rule-based bot in
[Euchre Lab](https://github.com/Meskupie/euchre-lab) (MIT License, Copyright (c)
2026 Michael Skupien).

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
  top right. Bid pills show only while bidding, except that the passes stay up
  while you discard as the dealer. Results appear in a banner over the page.
  It's kept short, to fit more screens.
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
public/models/
  current.onnx          the bots' network (10 MB), written by the trainer
src/
  main.tsx              entry — mounts <App>
  App.tsx               the game hook -> <Table>, and <LoadError> if needed
  engine/
    game.ts             pure Euchre rules — no React, no side effects
    search.ts           the AI — bestMove(state) looks ahead, then picks a move
    judge.worker.ts     runs the network for search.ts, on several cores
    search.wasm         the search and the network, from training/build_web.sh
    search-fast.wasm    the same, for browsers that can run it faster
    encode.ts           what the bots know and how their moves are numbered
    neural.ts           the network alone, through onnxruntime-web
    random.ts           the first AI — a random legal move
  hooks/
    useGame.ts          holds the state; runs the bots to your next decision
  ui/
    shared/
      types.ts          TableProps, the contract both tables implement
      labels.ts         bid labels, result lines, playable cards, suit symbols
      ThinkBar.tsx      the bar next to a bot that's thinking
      LoadError.tsx     the message shown when the network can't load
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
      Card, DealerButton
training/               the trainer, all in Rust (see its README)
```

## The engine contract

`hooks/useGame.ts` imports `bestMove` from exactly one engine file. To plug in a
different engine, change that one line:

```ts
import { bestMove } from "../engine/search";     // current: the network, looking ahead
// import { bestMove } from "../engine/neural";  // the network alone
// import { bestMove } from "../engine/random";  // random legal moves
```

```ts
bestMove(state)   // state: GameState (see engine/game.ts)
                  // -> an Action for state.toAct
```

Actions are `{ type: "pass" }`, `{ type: "order-up", alone }`,
`{ type: "call", suit, alone }`, `{ type: "discard", card }` and
`{ type: "play", card }`. `legalActions(state)` returns exactly what the player
to act may do. The hook `await`s each move, because the bots think in the
background. A remote service would work too.

If the network can't load, a message with a **Try again** button appears over
the table. The bots never fall back to random moves.

`encode.ts` has to match the Rust code exactly: `euchre_core/src/encode.rs` for
what the network sees, and `euchre_web/src/lib.rs` for what a bot tells the search.
If you change what the network sees, change it in both languages and train a new
network.

### How the bots think

`search.ts` tells the search only what a bot can know: its own cards and
everything that's been played or bid. The search lists the hands that the others
could have, weighs them by what they've done so far, and plays out deals drawn from
those lists (see [training/](training/README.md#searching-while-it-plays)). The
network judges about 13,000 positions for a card in trick 2, so up to four workers
share them. On a laptop, that takes 0.8 seconds on average in trick 2, 0.2 in trick
3 and less than 0.1 in trick 4. After 2 seconds, a bot plays the best card it has
found.

The random bot bids in stages, so making trump isn't weighted by how many ways
there are to make it: a coin flip between passing and making trump, then a
random suit (round 2), then a coin flip to go alone. Discards and card plays are
a uniform pick among the legal ones.
