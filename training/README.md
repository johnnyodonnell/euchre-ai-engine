# Training the Euchre bot

One neural network learns Euchre by playing itself, on an ASUS Ascent GX10
(`asus-nvidia`). All of it is Rust. The app plays the network in the browser.

- `euchre_core/` has the rules (a port of `src/engine/game.ts`), what the
  network sees, the search that looks ahead before a card, a check for hands whose
  points are settled, and two simple bots: random and the yardstick. It has no
  dependencies and builds anywhere.
- `euchre_train/` is the `euchre` program: the network, learning, Elo tests,
  matches and the export for the browser. It runs on the GPU through
  [tch](https://github.com/LaurentMazare/tch-rs), which calls libtorch.
- `euchre_web/` has the app's bots: the same search, and the network's maths for
  browsers. `build_web.sh` compiles them to WebAssembly and puts them in the app.

## How it learns

- Each step plays 8,192 new hands, with the network in all four seats, and
  learns from them once.
- Moves that led to more points than the network expected become more likely
  (REINFORCE with a learned baseline). A small bonus for varied choices, which
  fades over the first 250 million hands, keeps it exploring.
- The network has 741 yes/no inputs (listed in `encode.rs`), 4 residual blocks,
  512 wide, and 33 moves. It never sees another player's cards.
- A follow-up run can add a helper, a second network that sees all four hands.
  It's only used in training: it predicts each hand's result better, so the bot
  learns less from luck.
- Copies saved for testing use a running average of the weights.

## Learning with search

With `--search`, the network learns more from each hand. In tricks 2 to 4, the
trainer tries every legal card on the real deal and plays the hand out, with
everyone making the network's favourite moves after it. So the network learns
how all of its cards compare, not just how the one it played turned out.
Everyone still sees only their own cards, and bids, discards and trick 1 are
learned as before.

There are two versions:

- `--search a`: a card counts by the odds the network gives it, as in normal
  training.
- `--search b`: a card counts by the square root of its odds, so cards that the
  network thinks unlikely count more.

A hand takes longer this way (see [Speed](#speed)). So the bonus for varied
choices fades by the clock, over the 1.8 hours that 250 million hands took in the
first run.

### What it gained

`run4` learned this way, with version B, for 55 hours. Its best copy wins **50.74
in 100** (± 0.05) against `run1`'s best copy, which learned without search. They
played 4 million games on new deals, and neither one searched. Before the run, we
had set the bar at 50.7.

| Training time | Wins in 100 against `run1`'s best copy | Against the yardstick |
| --- | --- | --- |
| 10 minutes | 23.8 | 53.8 |
| 15 minutes | 40.8 | 73.4 |
| 1 hour | 47.0 | 76.9 |
| 2 hours | 48.9 | 76.8 |
| 5 hours | 49.7 | 76.8 |
| 14 hours | 50.3 | 76.9 |
| 19 hours (learning rate drops to 0.0003) | 50.4 | 76.8 |
| 31 hours (drops to 0.0001) | 50.6 | 76.9 |
| 54.5 hours (the best copy) | 50.8 | 77.0 |

These are 400,000 games (± 0.15) against `run1`'s best copy and 100,000 (± 0.3)
against the yardstick.

- **Some of the gain comes from the longer run.** After 14 hours, as long as `run1`
  trained, `run4` was at 50.3. After 27 hours it was at 50.6, while `run2`, without
  search, got to 50.3 in the same time.
- **The yardstick hardly notices.** Both networks win 77 in 100 against it.
- **The network took in about a fifth of what the search can find.** Searching
  while it plays still helps, but less than before (see
  [below](#searching-while-it-plays)).

### Why we chose version B

We trained both versions for 2 hours from the same random start (`run3` is A,
`run4` is B). Then they played matches of 400,000 games, with nobody searching:

| Match | Wins in 100 |
| --- | --- |
| A against `run1`'s 2-hour copy | 50.2 |
| B against `run1`'s 2-hour copy | 50.4 |
| B against A | 50.2 |

The margin of error is 0.15. It covers the luck of the cards, but not luck in
the training, and we trained each version only once. So we also asked which one
should be better:

- **For B:** search gives us a result for every card, and all of them are
  equally reliable. The odds are only the network's current opinion, which is
  what we're trying to improve. In A, the surer the network gets, the less it
  learns from its other cards. In a simple model, A takes about 3 times as long
  as B to correct a card that wrongly has 1% odds, and 11 times as long at
  0.1%. After 15 hours of `run1`, a third of what the network missed was still
  on cards under 1%.
- **For A:** most unlikely cards really are bad, and A aims directly at the
  most points on average. Our network is too small to get every position right,
  so A might do a little better in the very end. That's why B only goes part of
  the way. In a small test, counting every card the same taught the network
  about a third as much as either version.

Then we checked the logic on a million hands. All of B's lead came from tricks
2 to 4, the only part where the versions differ. It appeared in the second
hour, when the networks become sure of their cards, and it was biggest where
they were wrongly sure:

| Odds given to the card `run1`'s best copy plays | Points lost by B, compared with A |
| --- | --- |
| Under 5% | 24% fewer (± 8) |
| 5 to 20% | 21% fewer (± 10) |
| 20 to 40% | 13% fewer (± 8) |
| Over 40% | 5% fewer (± 14) |

One thing didn't fit: we expected most of the lead to come from cards under 5%,
but they explain only about a third of it.

We also checked whether B keeps changing its mind, because luck moves unlikely
cards more in B. It was as steady as A. Of the cards that rose from under 20%
to favourite within half an hour, 7% had fallen back half an hour later,
against 9% in A.

What the research says:

- [Neural Replicator Dynamics](https://arxiv.org/abs/1906.00190) (DeepMind)
  describes the same weakness in A's way of learning: raising a move that has
  low odds "can be very slow". Its fix is to count every move the same. That
  learned faster and played better in all three small games they tried.
- [DeepNash](https://arxiv.org/abs/2206.15378), DeepMind's Stratego program,
  uses that fix. It ranked among the top human players.
- [A later paper](https://arxiv.org/abs/2206.02036) tried a blend of the two on
  two simple single-player tasks, and it did slightly worse than the normal
  way. It only saw the results of the moves it played, though, and we see them
  all.
- We found no paper that uses the square root. It's our own middle way, so the
  evidence for it is the trial above.

A 2-hour trial shows how fast each version learns, not where it levels off.
Since the long run may take as long as it needs, that's still an open question.
We decided to train with one version from start to finish, and logic and trial
both point to B.

### Real deals or guessed ones?

In training, the search plays the cards out on the real deal. That isn't cheating:
the network never sees the hidden cards, and each position comes up with every
deal that fits it, as often as it really happens. So over many hands, it learns
from the same averages as if it had guessed the deals. We compared the two on
42,560 decisions by `run4`'s best copy, and they agreed within the margin of error.

What guesses would change is the luck. Each position would get an average over many
deals instead of one lucky or unlucky one. But they can't make up for what they
cost. With 300 guesses, a position tells us at most as much as 300 positions with
their real deals do, and it takes as long as about 700 of them. Every guess is
played out like a real deal, and finding likely ones means asking the network about
thousands of hands first.

- **In our test, real deals taught much more.** We gave both ways 75 seconds to
  improve the last layer of a young network. Real deals gained 4.3 thousandths of a
  point a hand (± 0.5), and 300 guesses for each position gained 0.5 (± 0.3).
- **Research agrees.** [A theory paper](https://jmlr.org/papers/v17/10-364.html)
  advises trying each position once, and as many positions as possible. The makers
  of [DouZero](https://arxiv.org/abs/2106.06135), a strong card bot, found the luck
  "greatly outweighed by the scalability it provides".

So guessed deals should lead to the same network, only much later. One idea does
need them, though: letting the bots look ahead while they play the training games.
With the real deal, that would be cheating. Bids and trick 1 would then be learned
at a table like the app's. We haven't tried it, and we'd expect little from it: when
one team looks ahead, only 2.6% of hands end differently.

After training, we tried both on `run4`'s best copy, and neither made its last layer
any better (-0.4 ± 0.2 with guesses, 0.0 ± 0.1 with real deals). That doesn't mean the
network has nothing left to learn: with real deals, the test found nothing to gain in
`run1`'s best copy either, and `run4` still beat it. The search still finds better
cards while the bot plays, too. Our guess is that the network's size is the limit now.

### Why trick 1 is left out

We measured how much `run1`'s best copy gains from
[searching while it plays](#searching-while-it-plays), in wins in 100 games:

| Guesses | Trick 1 | Trick 2 | Trick 3 | Trick 4 |
| --- | --- | --- | --- | --- |
| 100 | -0.1 | 0.4 | 1.1 | 0.6 |
| 300 | 0.1 | 0.6 | 1.2 | 0.6 |
| 1,000 | 0.2 | 0.7 | 1.3 | 0.7 |

The margin of error is about 0.05 for trick 1 and 0.1 to 0.2 for the others.

- **There's little to find.** When leading to trick 1, the best two cards are
  only 0.04 points apart on average, and the luck of a single deal is worth about
  0.9 points. It takes thousands of guesses to tell such cards apart. With 100,
  the search does more harm than good.
- **It's the slowest trick.** The whole hand is still to be played. In the app on a
  laptop, 1,000 guesses take 2.8 seconds on average in trick 1, against 0.8 in
  trick 2, 0.2 in trick 3 and less than 0.1 in trick 4.
- **It would slow down training.** Trick 1 would more than double the extra work,
  for about 7% of what the search can find.

### Why bids are left out

Search has nothing to add there. We tried every bid on 1,000 guesses at the
hidden cards, in 2,000 bidding decisions by `run1`'s best copy. Better bids
would have gained 0.0 ± 0.05 wins in 100, and better discards 0.03 ± 0.03. Better
cards would have gained 2.5 ± 0.5 in the same test.

Bids are easier to learn. The first round has only about 423,000 different
decisions (hand, upcard and seat), and a long run meets each of them thousands
of times. That's enough for normal training to see through the luck. From trick
2 on, nearly every position is new.

Against casual players, better bids do gain something, but only for a bot that
knows how those players play. All of this counts points. Bids that also look at the
score would gain about 1.3 (see
[How close is it to the limit?](#how-close-is-it-to-the-limit)).

## Searching while it plays

The app's bots also search before they play a card in tricks 2 to 4
(`search.rs`). They can't look at the real deal, so they guess it. The method is
called IIMC (Imperfect Information Monte Carlo):

1. List every hand that each other player could hold.
2. Weigh each one by how likely the network would have made that player's bids and
   plays with it.
3. Draw up to 1,000 deals from those lists.
4. Play every legal card out on each deal, with everyone making the network's
   favourite moves and seeing only their own cards.
5. Take the card with the best average, if it leads the network's own pick by at
   least one standard error. Otherwise the lead could be luck.

This is what it adds with 1,000 guesses, in wins in 100 games:

| | Trick 2 | Trick 3 | Trick 4 |
| --- | --- | --- | --- |
| `run1`'s best copy | 0.7 | 1.3 | 0.7 |
| `run4`'s best copy, trained with search | 0.6 | 1.0 | 0.5 |

In whole games, `run4`'s best copy wins 52.1 in 100 (± 0.5) with search against
itself without, and 51.7 (± 0.5) against `run1`'s best copy without. Against two
yardsticks it wins 77.2 (± 0.4) with search and 77.0 (± 0.3) without.

- **It has to use what everyone has done.** When it treated every possible deal as
  equally likely, the bot got weaker.
- **People get more leeway than bots.** The search expects a bot to make the
  network's favourite move 9 times in 10. For a person, it goes by the network's
  odds, and one move in 10 can be anything.
- **It works best against its own network.** The search expects a bot to have the
  network's habits, down to which of two equal cards it plays. `run1`'s best copy has
  other habits: its favourite is a different move in 1 of 5 decisions, though most of
  those are worth the same. With 300 guesses, we measured what the search gains
  against each, reading their moves with a bot's leeway or a person's, in wins in 100
  games (± 0.3):

  | | As a bot | As a person |
  | --- | --- | --- |
  | Against its own network | 2.4 | 1.6 |
  | Against `run1`'s best copy | 1.2 | 1.0 |

  So knowing the habits is worth 0.8 against its own network, and nothing we could
  measure against the other one. The rest of the gap is probably there because the
  search also plays the hands out as if everyone were the same network.
- **ISMCTS did worse.** It builds one tree of moves over all the guesses. With the
  same number of play-outs, it won 1.6 more games in 100 than `run1`'s best copy
  without search, against 2.5 for IIMC. When the network judged positions instead of
  playing the hands out, that was 0.7.

In the app, nearly all of the time goes to the network's maths, so
`euchre_web/src/net.rs` does that itself. It's about twice as fast on one core as
onnxruntime-web, which the app used before, with the same scores (within 0.0001).
It also saves a 15 MB download.

## How close is it to the limit?

In the long run, nobody can beat a perfect bot more than half the time. So we
measured how often a perfect thinker would beat our network: about **54 in 100**.
The app's bots, which look ahead in tricks 2 to 4, win 52.1 (± 0.5) against it.

The test looks at single decisions:

1. `run4`'s best copy plays all four seats, and we pick 32,000 of its decisions at
   random.
2. For each one, we list every hand the other players could hold, using only what
   the player could know. We weigh the hands by what the network would have done
   with them, and draw 2,000 deals.
3. Every legal move is played out on each deal, with everyone making the network's
   favourite moves after it. Half of the deals show which move is best. The other
   half measure how much better it is than the network's own, so a lucky pick
   doesn't count as a gain.
4. We add up the gains over a whole game.

This is what the best moves would gain, in wins in 100 games:

| | Best for points | Best for winning the game |
| --- | --- | --- |
| Bids and discards | under 0.1 | 1.3 |
| Trick 1 | 0.2 | 0.3 |
| Tricks 2 to 4 | 2.6 | 2.7 |
| **Together** | **2.9** | **4.3** |

The margin of error is 0.3 for tricks 2 to 4 and the sums, and 0.1 for the rest.

- **The score is most of what's left.** The network only learned to win points, and
  it never sees the score. Its bids are about perfect for points, but not for
  winning the game. Nearly all of that gap is in hands where a team already has 6
  points or more.
- **The app's bots already get about half of it.** Their 2.1 comes from tricks 2 to
  4, where they look ahead much like this test does.

Adding up single decisions works because a better player's lead is the sum of what
its moves gain over the network's, in the positions it gets into ([Kakade and
Langford, 2002](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf),
lemma 6.1). But the test has three blind spots:

- **It's only about beating this network.** Against people, there's more to win. Two
  bots that knew exactly how two yardsticks play would win about 5 more in 100 than
  the app's bots do.
- **It only knows positions from the network's own games.** A better player may get
  into others, where there's more to gain. The paper above warns about that, and it
  has happened in Go: [an opponent trained only to beat a superhuman
  bot](https://arxiv.org/abs/2211.00241) won over 97% of its games.
- **It changes one player's moves at a time.** Two partners who change their play
  together could find more.

Training an opponent that only has to beat our network would show how much the last
two matter. We haven't done that yet.

The test was a throwaway program and isn't in this repo.

## How it's measured

At 5, 10, 15 and 30 minutes, then every 30 minutes, a saved copy plays 20,000
games each against the top 2 copies, 3 older ones and the random bot. All
ratings are then refitted, with random at 0 Elo (`pool.json`).

The first time the best Elo gains less than 5 in 6 hours, the learning rate
drops from 0.001 to 0.0001. The second time, the run ends. It also ends at 2
hours if it looks broken.

A run with search goes on for as long as it keeps improving, even slowly. The
rate drops to 0.0003 and then to 0.0001, each time 12 hours bring less than 2
Elo. The run ends when a whole day at the last rate brings less than that.

At the very end, the best copy plays the yardstick, a rule-based bot that plays
like a solid casual player. It's a rewrite of the one in
[Euchre Lab](https://github.com/Meskupie/euchre-lab) (MIT License, Copyright (c)
2026 Michael Skupien).

## Speed

This is how many hands an hour training plays on `asus-nvidia`, with the miner
off:

| | Before 29 December 2026 | Now |
| --- | --- | --- |
| With search | 66 million | 113 million |
| Without | 140 million | 180 million |

- **Settled hands stop early.** The search used to play every hand out to its
  last card. In 64% of those positions, the points couldn't change any more,
  whatever anyone played. `settled.rs` spots them by trying every way to play the
  rest, up to 100 cards. The search learns the same points as before: in 500,000
  random positions and 2 million play-outs, the check was never wrong.
- **Inputs unpack faster.** They go to the GPU as packed bits. We used to unpack
  them with a lookup table, and the GPU treated every byte as a separate job. Bit
  shifts are about 6 times as fast.
- **libtorch uses one CPU thread.** The maths runs on the GPU, so its other 19
  threads only got in the way of ours.

## The runs so far

| Run | What it did | Training time | Best copy | Wins in 100 against `run1`'s |
| --- | --- | --- | --- | --- |
| `run1` | learned from scratch | 15 hours | `s0244024` | |
| `run2` | carried on from there with a helper | 12 hours | `s0372908` | 50.3 |
| `run3` | learned from scratch with search, version A | 2 hours | `s0016722` | 48.7 |
| `run4` | the same with version B | 55 hours | `s0493179` | 50.7 |

The app uses `s0493179`, which had played 4 billion hands. We'd have kept `run2`'s
version for a gain of 5 Elo or more, but it was only 2. Elo ratings from different
runs can't be compared, so the table shows wins. The
[main README](../README.md#how-strong-are-the-bots) has the full results.

## Setting up asus-nvidia

Everything goes in `~/Workspace/euchre-ai-engine/` (see `box_env.sh`). You need
Rust and [uv](https://docs.astral.sh/uv/).

libtorch for Arm with CUDA only comes inside PyTorch's Python package, so unpack
it from there. No Python runs. tch 0.26 needs exactly libtorch 2.13:

```
cd ~/Workspace/euchre-ai-engine
uv venv --python 3.12 libtorch
uv pip install --python libtorch/bin/python "torch==2.13.0+cu130" \
  --index-url https://download.pytorch.org/whl/cu130
```

## Commands

From this folder on your own computer:

```
./sync_to_box.sh                                  # copy the code over
./box.sh cargo build --release -p euchre_train    # build it there
```

Then on asus-nvidia, in `repo/training`, after `source ./box_env.sh`:

```
R=$EUCHRE_HOME/runs/run1
./target/release/euchre train --run $R            # start a run, or carry on
./target/release/euchre train --run R3 --search a # the same, learning with search
./target/release/euchre train --run R2 --from $R  # carry on from R's best, with a helper
./target/release/euchre match A B --games 20000   # random, yardstick, or a saved copy
./target/release/euchre match A:1000 B            # A looks ahead on 1,000 deals
./target/release/euchre export $R/snapshots/NAME.safetensors current.onnx
```

To use an exported network in the app, copy it to `public/models/current.onnx`.
After a change to `euchre_core` or `euchre_web`, run `./build_web.sh` on your own
computer to compile the app's bots again.

`train` also takes `--minutes N`, to stop after N minutes. Runs with the same
`--seed N` start from the same random network. To carry on with a run that uses
search, give it `--search` again.

`match` also takes `--partner P`, which seats P across from A instead of a
second A, and `--seed N` for different deals. With `:1000` after its name, a saved
copy looks ahead before it plays a card, like the app's bots, and expects the
random bot and the yardstick to play like people. 10,000 of those games take about
25 minutes.

## Long runs

A run saves everything it needs about once a minute, so it carries on after a
crash or a restart. Long runs go through a systemd user service on asus-nvidia,
`euchre-train`. It starts a copy of the program kept in the run's folder, so
building new code can't disturb them. It also keeps the program on the 10 fast
cores, which is about 3% faster.

To start another one, from `~/Workspace/euchre-ai-engine`:

```
mkdir runs/run3
cp repo/training/target/release/euchre runs/run3/
nano ~/.config/systemd/user/euchre-train.service  # set the run's folder, options and log
systemctl --user daemon-reload
systemctl --user enable --now euchre-train
```

When it has finished, run `systemctl --user disable euchre-train` so it doesn't
start at the next boot.

The logs are in `logs/`, with times in UTC. Every test refits all the ratings,
so the Elo in an old log line doesn't compare with a newer one. Compare copies
in the run's `pool.json` instead.
