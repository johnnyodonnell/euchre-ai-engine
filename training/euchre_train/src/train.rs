//! The training run: play new hands, learn from them once, repeat, with an Elo
//! test every 30 minutes. A run is a folder:
//!
//!   checkpoint.safetensors   everything needed to carry on, saved every minute
//!   snapshots/               the copy saved for each Elo test
//!   pool.json                ratings and results
//!   finished                 why the run ended; it won't start again

use std::path::{Path, PathBuf};
use std::time::Instant;

use euchre_core::rng::Rng;
use tch::{Device, Tensor};

use crate::elo::{snapshot, Pool, Report};
use crate::learn::{Bonus, Learner, StepStats};
use crate::net::{self, Io};
use crate::play::{self_play, Bidding};
use crate::util::{flag, hottest, log, num};

/// New hands per learning step.
const HANDS: usize = 8192;
const RATE: f64 = 1e-3;
const LOW_RATE: f64 = 1e-4;
/// The entropy bonus falls from the first to the second over this many hands.
const BONUS: (f64, f64) = (0.05, 0.01);
const BONUS_HANDS: f64 = 250e6;
/// Tests come early at first, then every 30 minutes.
const EARLY_TESTS: [f64; 3] = [5.0, 10.0, 15.0];
const TEST_EVERY: f64 = 30.0;
/// The run has levelled off when the best rating gains less than this much in
/// this many minutes. The first time, the learning rate drops. The second time,
/// the run ends.
const MIN_GAIN: f64 = 5.0;
const PATIENCE: f64 = 360.0;
/// By now a healthy run beats random almost always and is still improving.
const HEALTH_CHECK: f64 = 120.0;
/// Tests start a little after they're due.
const SLACK: f64 = 5.0;

struct Run {
    dir: PathBuf,
    learner: Learner,
    hands: f64,
    minutes: f64,
    /// When the learning rate dropped, in minutes of training, or -1.
    dropped: f64,
}

impl Run {
    fn open(dir: PathBuf, device: Device) -> Run {
        std::fs::create_dir_all(dir.join("snapshots")).expect("make the run folder");
        let path = dir.join("checkpoint.safetensors");
        if !path.exists() {
            log(format!("[train] new run, {} weights, {device:?}", net::weight_count()));
            return Run { dir, learner: Learner::new(net::init(device)), hands: 0.0, minutes: 0.0, dropped: -1.0 };
        }
        let get = |name| net::load(&path, name, device);
        let p = Vec::<f64>::try_from(get("progress")).expect("progress");
        log(format!("[train] resuming at step {}, {:.0} minutes in", p[0], p[2]));
        let learner = Learner::resume(get("weights"), get("m1"), get("m2"), get("average"), p[0] as i64);
        Run { dir, learner, hands: p[1], minutes: p[2], dropped: p[3] }
    }

    fn save(&self) {
        let l = &self.learner;
        let progress = Tensor::from_slice(&[l.step as f64, self.hands, self.minutes, self.dropped]);
        net::save(
            &self.dir.join("checkpoint.safetensors"),
            &[("weights", &l.weights), ("average", &l.average), ("m1", &l.m1), ("m2", &l.m2), ("progress", &progress)],
        );
    }

    fn rate(&self) -> f64 {
        if self.dropped < 0.0 { RATE } else { LOW_RATE }
    }

    fn bonus(&self) -> Bonus {
        let b = BONUS.0 + (BONUS.1 - BONUS.0) * (self.hands / BONUS_HANDS).min(1.0);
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
        let gain = pool.best_rating(0.0, now) - pool.best_rating(0.0, now - PATIENCE + SLACK);
        if now - self.dropped.max(0.0) < PATIENCE - SLACK || gain >= MIN_GAIN {
            return None;
        }
        if self.dropped >= 0.0 {
            return Some(format!("the best Elo gained only {gain:.1} in {:.0} hours", PATIENCE / 60.0));
        }
        self.dropped = now;
        log(format!("[train] the best Elo gained only {gain:.1}: learning rate down to {LOW_RATE}"));
        None
    }
}

fn next_test(last: f64) -> f64 {
    let early = EARLY_TESTS.into_iter().find(|&t| t > last);
    early.unwrap_or(((last / TEST_EVERY).floor() + 1.0) * TEST_EVERY)
}

/// `--run DIR` is the run's folder. `--minutes N` stops after N minutes, for a trial.
pub fn train(args: &[String]) {
    let dir = PathBuf::from(flag(args, "--run").expect("--run DIR"));
    let limit: f64 = num(args, "--minutes", f64::INFINITY);
    if let Ok(why) = std::fs::read_to_string(dir.join("finished")) {
        return log(format!("[train] this run has finished: {}", why.trim()));
    }
    let device = Device::cuda_if_available();
    assert!(device.is_cuda(), "no GPU found");
    tch::manual_seed(seed());
    let io = Io::new(device);
    let mut rng = Rng::new(seed() as u64);
    let mut run = Run::open(dir, device);
    let mut pool = Pool::load(&run.dir);
    let mut test_at = next_test(pool.last_test());

    let (mut clock, start) = (Instant::now(), run.minutes);
    let (mut minute, mut half_hour) = (Window::new(), Window::new());
    loop {
        let weights = net::cast(&net::pieces(&run.learner.weights));
        let (decisions, bidding) = self_play(&io, &weights, HANDS, &mut rng);
        let (gradient, stats) = run.learner.gradient(&io, &decisions, run.bonus());
        run.learner.update(gradient, run.rate());
        run.hands += HANDS as f64;
        run.minutes += clock.elapsed().as_secs_f64() / 60.0;
        clock = Instant::now();
        minute.add(&bidding, &stats);
        half_hour.add(&bidding, &stats);

        if minute.start.elapsed().as_secs() >= 60 {
            run.save();
            log(format!("[train] {:.0} min, step {}, {minute}", run.minutes, run.learner.step));
            minute = Window::new();
        }
        if run.minutes >= test_at {
            let speed = half_hour.speed();
            let name = format!("s{:07}", run.learner.step);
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
            "{:.1}M hands/hour, value loss {:.4}, entropy {:.3} bids {:.3} cards, {}, {:.0} °C",
            self.speed() / 1e6,
            mean(self.stats.value_loss),
            mean(self.stats.bid_entropy),
            mean(self.stats.card_entropy),
            self.bidding,
            hottest()
        )
    }
}
