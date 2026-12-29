# Training the Euchre bot

One neural network learns Euchre by playing itself, on an ASUS Ascent GX10
(`asus-nvidia`). All of it is Rust. The app plays the network in the browser.

- `euchre_core/` has the rules (a port of `src/engine/game.ts`), what the
  network sees, a check for hands whose points are settled, and two simple bots:
  random and the yardstick. It has no dependencies and builds anywhere.
- `euchre_train/` is the `euchre` program: the network, learning, Elo tests,
  matches and the export for the browser. It runs on the GPU through
  [tch](https://github.com/LaurentMazare/tch-rs), which calls libtorch.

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

### Why trick 1 is left out

We measured how much the bot in the app gains from searching while it plays. It
guesses the hidden cards many times, plays each legal card out on every guess
and picks the best one (IIMC, see `notes.txt`). This is what that adds, in wins
in 100 games:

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
- **It's the slowest trick.** The whole hand is still to be played. On a laptop,
  1,000 guesses would take 4 to 5 seconds in trick 1, against 2.3 in trick 2, 0.7
  in trick 3 and 0.1 in trick 4.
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
knows how those players play.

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

| Run | What it did | Training time | Best copy | Elo |
| --- | --- | --- | --- | --- |
| `run1` | learned from scratch | 15 hours | `s0244024` | 972 |
| `run2` | carried on from there with a helper | 12 hours | `s0372908` | 974 |

The app uses `s0244024`, which had played 2 billion hands. We'd have kept the
helper's version for a gain of 5 Elo or more. In 400,000 games between the two,
it won 50.3%, and both do equally well against the yardstick. The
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
./target/release/euchre export $R/snapshots/NAME.safetensors current.onnx
```

To use an exported network in the app, copy it to `public/models/current.onnx`.

`train` also takes `--minutes N`, to stop after N minutes. Runs with the same
`--seed N` start from the same random network. To carry on with a run that uses
search, give it `--search` again.

`match` also takes `--partner P`, which seats P across from A instead of a
second A, and `--seed N` for different deals.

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
