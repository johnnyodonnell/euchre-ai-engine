//! The training run: play new hands, learn from them once, repeat, with an Elo
//! test every 30 minutes. A run is a folder:
//!
//!   checkpoint.safetensors   everything needed to carry on, saved every minute
//!   snapshots/               the copy saved for each Elo test
//!   pool.json                ratings and results
//!   finished                 why the run ended; it won't start again
//!
//! A run can also carry on from another's best copy with a helper that sees
//! every hand (see learn.rs). It keeps the other run's clock and pool, so the
//! ratings of both are on one scale.
//!
//! With search, a run learns from every legal card in tricks 2 to 4 (see learn.rs).
//! Each hand takes longer, so two things differ: the bonus falls by the clock, and
//! the run gets more time to level off.

use std::path::{Path, PathBuf};
use std::time::Instant;

use euchre_core::rng::Rng;
use tch::{Device, Tensor};

use crate::elo::{snapshot, Pool, Report};
use crate::learn::{Bonus, Learner, StepStats, Trained};
use crate::net::{self, Io, Which};
use crate::play::{self_play, Bidding};
use crate::util::{flag, hottest, log, num};

/// New hands per learning step.
const HANDS: usize = 8192;
const RATE: f64 = 1e-3;
const LOW_RATE: f64 = 1e-4;
/// The entropy bonus falls from the first to the second over this many hands.
const BONUS: (f64, f64) = (0.05, 0.01);
const BONUS_HANDS: f64 = 250e6;
/// With search it falls over this many minutes, which is how long the first run
/// took to play those hands.
const BONUS_MINUTES: f64 = 108.0;
/// Tests come early at first, then every 30 minutes.
const EARLY_TESTS: [f64; 3] = [5.0, 10.0, 15.0];
const TEST_EVERY: f64 = 30.0;
/// The run has levelled off when the best rating gains less than this much in
/// this many minutes. The first time, the learning rate drops. The second time,
/// the run ends.
const MIN_GAIN: f64 = 5.0;
const PATIENCE: f64 = 360.0;
/// With search, a run ends below this gain instead, or after this many minutes. The
/// rate then drops in time to leave it `PATIENCE`.
const SEARCH_MIN_GAIN: f64 = 2.0;
const SEARCH_LONGEST: f64 = 1800.0;
/// By now a healthy run beats random almost always and is still improving.
const HEALTH_CHECK: f64 = 120.0;
/// A new helper learns alone for this many minutes before the player listens to it.
const HELPER_ALONE: f64 = 15.0;
/// Tests start a little after they're due.
const SLACK: f64 = 5.0;

struct Run {
    dir: PathBuf,
    learner: Learner,
    hands: f64,
    minutes: f64,
    /// When the learning rate dropped, in minutes of training, or -1.
    dropped: f64,
    /// When this run took over from another, in minutes of training, or 0.
    began: f64,
    /// With search, a card counts by its odds to this power.
    search: Option<f64>,
}

impl Run {
    /// Carry on with the run in `dir`, or start it: afresh, or `from` another.
    fn open(dir: PathBuf, from: Option<PathBuf>, device: Device) -> Run {
        std::fs::create_dir_all(dir.join("snapshots")).expect("make the run folder");
        let path = dir.join("checkpoint.safetensors");
        if path.exists() {
            let run = Run::load(dir, &path, device);
            log(format!("[train] resuming at step {}, {:.0} minutes in", run.learner.player.step, run.minutes));
            return run;
        }
        if let Some(from) = from {
            return Run::take_over(dir, &from, device);
        }
        log(format!("[train] new run, {} weights, {device:?}", net::weight_count(Which::Player)));
        let learner = Learner::new(net::init(Which::Player, device));
        Run { dir, learner, hands: 0.0, minutes: 0.0, dropped: -1.0, began: 0.0, search: None }
    }

    fn load(dir: PathBuf, path: &Path, device: Device) -> Run {
        let get = |name| net::load(path, name, device);
        // Step, hands, minutes, dropped, then began and the helper's step if there's a helper.
        let p = Vec::<f64>::try_from(get("progress")).expect("progress");
        let player = Trained::resume(get("weights"), Which::Player, get("m1"), get("m2"), p[0] as i64);
        let helper = p.get(5).map(|&step| {
            Trained::resume(get("helper"), Which::Helper, get("helper_m1"), get("helper_m2"), step as i64)
        });
        let learner = Learner { player, average: get("average"), helper };
        let began = *p.get(4).unwrap_or(&0.0);
        Run { dir, learner, hands: p[1], minutes: p[2], dropped: p[3], began, search: None }
    }

    /// Start with another run's best copy, optimizer state, clock and pool, and a new helper.
    fn take_over(dir: PathBuf, from: &Path, device: Device) -> Run {
        let pool = Pool::load(from);
        let best = pool.best().expect("a tested copy").clone();
        for file in std::fs::read_dir(from.join("snapshots")).expect("snapshots").flatten() {
            std::fs::copy(file.path(), dir.join("snapshots").join(file.file_name())).expect("copy a snapshot");
        }
        pool.save(&dir);
        let mut run = Run::load(dir, &from.join("checkpoint.safetensors"), device);
        let old = run.learner.player;
        let weights = net::load(&snapshot(from, &best), "average", device);
        run.learner = Learner {
            average: weights.copy(),
            player: Trained::resume(weights, Which::Player, old.m1, old.m2, old.step),
            helper: Some(Trained::new(net::init(Which::Helper, device), Which::Helper)),
        };
        (run.began, run.dropped) = (run.minutes, -1.0);
        log(format!("[train] carrying on from {best} in {from:?}, with a new helper"));
        run
    }

    fn save(&self) {
        let Learner { player, average, helper } = &self.learner;
        let mut progress = vec![player.step as f64, self.hands, self.minutes, self.dropped];
        let mut all = vec![("weights", &player.weights), ("average", average), ("m1", &player.m1), ("m2", &player.m2)];
        if let Some(h) = helper {
            progress.extend([self.began, h.step as f64]);
            all.extend([("helper", &h.weights), ("helper_m1", &h.m1), ("helper_m2", &h.m2)]);
        }
        let progress = Tensor::from_slice(&progress);
        all.push(("progress", &progress));
        net::save(&self.dir.join("checkpoint.safetensors"), &all);
    }

    /// The helper is still learning alone.
    fn helper_alone(&self) -> bool {
        self.learner.helper.is_some() && self.minutes < self.began + HELPER_ALONE
    }

    fn rate(&self) -> f64 {
        if self.dropped < 0.0 { RATE } else { LOW_RATE }
    }

    fn bonus(&self) -> Bonus {
        let faded = if self.search.is_some() { self.minutes / BONUS_MINUTES } else { self.hands / BONUS_HANDS };
        let b = BONUS.0 + (BONUS.1 - BONUS.0) * faded.min(1.0);
        Bonus { bids: b, cards: b }
    }

    /// What the latest ratings mean for the run: Some(reason) to end it.
    fn judge(&mut self, pool: &Pool, report: &Report, last_test: f64) -> Option<String> {
        let now = self.minutes;
        if last_test < HEALTH_CHECK && now >= HEALTH_CHECK {
            if report.beats_random < 0.99 {
                return Some(format!("it still loses {:.1}% of games to random", 100.0 * (1.0 - report.beats_random)));
            }
            let hour_ago = now - 60.0 + SLACK;
            if pool.best_rating(hour_ago, now) <= pool.best_rating(0.0, hour_ago) {
                return Some("Elo hasn't risen in the last hour".into());
            }
        }
        let dropped = self.dropped >= 0.0;
        let (min_gain, longest) = match self.search {
            Some(_) if dropped => (SEARCH_MIN_GAIN, SEARCH_LONGEST),
            Some(_) => (MIN_GAIN, SEARCH_LONGEST - PATIENCE),
            None => (MIN_GAIN, f64::INFINITY),
        };
        let gain = pool.best_rating(0.0, now) - pool.best_rating(0.0, now - PATIENCE + SLACK);
        let level = now - self.dropped.max(self.began) >= PATIENCE - SLACK && gain < min_gain;
        if !level && now < longest {
            return None;
        }
        let why = if level {
            format!("the best Elo gained only {gain:.1} in {:.0} hours", PATIENCE / 60.0)
        } else {
            format!("{:.0} hours are up", longest / 60.0)
        };
        if dropped {
            return Some(why);
        }
        self.dropped = now;
        log(format!("[train] {why}: learning rate down to {LOW_RATE}"));
        None
    }
}

fn next_test(last: f64) -> f64 {
    let early = EARLY_TESTS.into_iter().find(|&t| t > last);
    early.unwrap_or(((last / TEST_EVERY).floor() + 1.0) * TEST_EVERY)
}

/// `--run DIR` is the run's folder. `--from DIR` starts it from another run's
/// best copy, with a helper. `--search a` tries every legal card in tricks 2 to 4
/// and counts it by its odds; with `b`, by their square root. `--minutes N` stops
/// after N minutes, for a trial. Runs with the same `--seed` start with the same
/// random weights.
pub fn train(args: &[String]) {
    let dir = PathBuf::from(flag(args, "--run").expect("--run DIR"));
    let limit: f64 = num(args, "--minutes", f64::INFINITY);
    let search = flag(args, "--search").map(|way| match way.as_str() {
        "a" => 1.0,
        "b" => 0.5,
        _ => panic!("--search a or b, not {way}"),
    });
    if let Ok(why) = std::fs::read_to_string(dir.join("finished")) {
        return log(format!("[train] this run has finished: {}", why.trim()));
    }
    let device = Device::cuda_if_available();
    assert!(device.is_cuda(), "no GPU found");
    tch::manual_seed(num(args, "--seed", seed()));
    let mut run = Run { search, ..Run::open(dir, flag(args, "--from").map(PathBuf::from), device) };
    tch::manual_seed(seed());
    let io = Io::new(device);
    let mut rng = Rng::new(seed() as u64);
    let mut pool = Pool::load(&run.dir);
    let mut test_at = next_test(pool.last_test());

    let (mut clock, start) = (Instant::now(), run.minutes);
    let (mut minute, mut half_hour) = (Window::new(), Window::new());
    loop {
        let weights = net::cast(&net::pieces(&run.learner.player.weights, Which::Player));
        let (decisions, bidding) = self_play(&io, &weights, HANDS, search.is_some(), &mut rng);
        let (gradients, stats) = run.learner.gradients(&io, &decisions, run.bonus(), search);
        run.learner.update(gradients, run.rate(), run.helper_alone());
        run.hands += HANDS as f64;
        run.minutes += clock.elapsed().as_secs_f64() / 60.0;
        clock = Instant::now();
        minute.add(&bidding, &stats);
        half_hour.add(&bidding, &stats);

        if minute.start.elapsed().as_secs() >= 60 {
            run.save();
            log(format!("[train] {:.0} min, step {}, {minute}", run.minutes, run.learner.player.step));
            minute = Window::new();
        }
        if run.minutes >= test_at && !run.helper_alone() {
            let speed = half_hour.speed();
            let name = format!("s{:07}", run.learner.player.step);
            net::save(&snapshot(&run.dir, &name), &[("average", &run.learner.average)]);
            let last = pool.last_test();
            let report = pool.test(&io, &run.dir, &name, run.minutes);
            log(format!(
                "[elo] {name} at {:.1} h: Elo {:.0}, beats random {:.2}%, {}, {:.1}M hands/hour, {:.0} °C, best {} at {:.0}",
                run.minutes / 60.0,
                report.rating,
                100.0 * report.beats_random,
                half_hour.bidding,
                speed / 1e6,
                hottest(),
                pool.best().unwrap(),
                pool.best_rating(0.0, f64::INFINITY),
            ));
            let end = run.judge(&pool, &report, last);
            // The test's own time counts too: the rules are in hours of the run.
            run.minutes += clock.elapsed().as_secs_f64() / 60.0;
            run.save();
            if let Some(why) = end {
                finish(&run.dir, &why, &pool);
                return;
            }
            test_at = next_test(run.minutes.max(test_at));
            (minute, half_hour, clock) = (Window::new(), Window::new(), Instant::now());
        }
        if run.minutes - start >= limit {
            run.save();
            return log(format!("[train] stopping after {limit} minutes, as asked: {half_hour}"));
        }
    }
}

fn finish(dir: &Path, why: &str, pool: &Pool) {
    let best = pool.best().expect("a tested copy");
    log(format!("[train] finished: {why}. Best copy: {best}"));
    std::fs::write(dir.join("finished"), format!("{why}\n")).expect("write finished");
}

fn seed() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as i64
}

/// Averages over a stretch of training.
struct Window {
    start: Instant,
    bidding: Bidding,
    stats: StepStats,
    steps: f64,
}

impl Window {
    fn new() -> Window {
        Window { start: Instant::now(), bidding: Bidding::default(), stats: StepStats::default(), steps: 0.0 }
    }

    fn add(&mut self, b: &Bidding, s: &StepStats) {
        self.bidding.add(b);
        self.stats.value_loss += s.value_loss;
        self.stats.helper_loss += s.helper_loss;
        self.stats.bid_entropy += s.bid_entropy;
        self.stats.card_entropy += s.card_entropy;
        self.steps += 1.0;
    }

    /// Hands an hour.
    fn speed(&self) -> f64 {
        self.bidding.hands as f64 / self.start.elapsed().as_secs_f64() * 3600.0
    }
}

impl std::fmt::Display for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let mean = |x: f64| x / self.steps.max(1.0);
        write!(
            f,
            "{:.1}M hands/hour, value loss {:.4} (helper {:.4}), entropy {:.3} bids {:.3} cards, {}, {:.0} °C",
            self.speed() / 1e6,
            mean(self.stats.value_loss),
            mean(self.stats.helper_loss),
            mean(self.stats.bid_entropy),
            mean(self.stats.card_entropy),
            self.bidding,
            hottest()
        )
    }
}
