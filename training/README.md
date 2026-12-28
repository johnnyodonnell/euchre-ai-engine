# Training the Euchre bot

One neural network learns Euchre by playing itself, on an ASUS Ascent GX10
(`asus-nvidia`). All of it is Rust. The app plays the network in the browser.

- `euchre_core/` has the rules (a port of `src/engine/game.ts`), what the
  network sees, and two simple bots: random and the yardstick. It has no
  dependencies and builds anywhere.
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

A hand takes twice as long this way: about 68 million an hour instead of 140
million. So the bonus for varied choices fades by the clock, over the 1.8 hours
that 250 million hands took in the first run.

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
building new code can't disturb them.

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
