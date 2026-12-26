//! The Elo test, the main measure of progress. The method is the one chess,
//! fox-lite and quoridor share: a new copy of the network plays the top 2
//! copies, 3 older ones and the random bot, then every rating is refitted from
//! all results so far, with random held at 0. It's all kept in pool.json.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::net::Io;
use crate::play::{play_match, Player};
use crate::util::{log, replace_file};

const RANDOM: &str = "random";
const TOP: usize = 2;
const OLDER: usize = 3;
/// Games against each opponent: an error of about 2.5 Elo.
const GAMES: usize = 20_000;

#[derive(Serialize, Deserialize, Clone)]
pub struct Copy {
    /// Minutes of training when it was saved.
    pub minutes: f64,
    pub rating: f64,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct MatchResult {
    pub a: String,
    pub b: String,
    pub wins_a: usize,
    pub games: usize,
}

#[derive(Serialize, Deserialize, Default)]
pub struct Pool {
    /// Saved copies by name (snapshots/NAME.safetensors), and the random bot.
    pub copies: BTreeMap<String, Copy>,
    pub results: Vec<MatchResult>,
}

pub struct Report {
    pub rating: f64,
    /// Share of games won against the random bot.
    pub beats_random: f64,
}

impl Pool {
    pub fn load(run: &Path) -> Pool {
        match std::fs::read_to_string(run.join("pool.json")) {
            Ok(text) => serde_json::from_str(&text).expect("pool.json"),
            Err(_) => Pool::default(),
        }
    }

    pub fn save(&self, run: &Path) {
        let text = serde_json::to_string_pretty(self).expect("pool.json");
        replace_file(&run.join("pool.json"), |tmp| std::fs::write(tmp, text).expect("write pool.json"));
    }

    /// The saved copies, without the random bot.
    fn networks(&self) -> impl Iterator<Item = (&String, &Copy)> {
        self.copies.iter().filter(|(n, _)| *n != RANDOM)
    }

    /// The best rating among copies saved in `from..=to` minutes of training.
    pub fn best_rating(&self, from: f64, to: f64) -> f64 {
        let within = self.networks().filter(|(_, c)| c.minutes >= from && c.minutes <= to);
        within.map(|(_, c)| c.rating).fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn best(&self) -> Option<&String> {
        self.networks().max_by(|a, b| a.1.rating.total_cmp(&b.1.rating)).map(|(n, _)| n)
    }

    /// When the last test was, in minutes of training.
    pub fn last_test(&self) -> f64 {
        self.networks().map(|(_, c)| c.minutes).fold(0.0, f64::max)
    }

    /// Test the copy `name`, already saved in snapshots/, and refit every rating.
    pub fn test(&mut self, io: &Io, run: &Path, name: &str, minutes: f64) -> Report {
        // A copy tested again after a crash starts over.
        self.results.retain(|r| r.a != name && r.b != name);
        self.copies.remove(name);
        self.copies.entry(RANDOM.into()).or_insert(Copy { minutes: 0.0, rating: 0.0 });
        let opponents = opponents(&self.copies);
        self.copies.insert(name.into(), Copy { minutes, rating: 0.0 });

        let me = Player::load(&snapshot(run, name).to_string_lossy(), io);
        let mut beats_random = 0.0;
        let mut lines = Vec::new();
        for opponent in opponents {
            let them = match opponent.as_str() {
                RANDOM => Player::Random,
                other => Player::load(&snapshot(run, other).to_string_lossy(), io),
            };
            let wins = play_match(io, [&me, &me], [&them, &them], GAMES, self.results.len() as u64 + 1);
            let share = wins as f64 / GAMES as f64;
            if opponent == RANDOM {
                beats_random = share;
            }
            lines.push(format!("{opponent} {:.1}%", 100.0 * share));
            self.results.push(MatchResult { a: name.into(), b: opponent, wins_a: wins, games: GAMES });
        }
        log(format!("[elo] {name} wins against: {}", lines.join(", ")));

        let names: Vec<String> = self.copies.keys().cloned().collect();
        for (n, rating) in fit_elo(&names, &self.results) {
            self.copies.get_mut(&n).unwrap().rating = (rating * 10.0).round() / 10.0;
        }
        self.save(run);
        Report { rating: self.copies[name].rating, beats_random }
    }
}

pub fn snapshot(run: &Path, name: &str) -> PathBuf {
    run.join("snapshots").join(format!("{name}.safetensors"))
}

/// Bradley-Terry ratings, one Newton step per copy in turn. The random bot stays at 0,
/// and a slight pull towards 0 keeps a copy that never loses finite.
pub fn fit_elo(names: &[String], results: &[MatchResult]) -> HashMap<String, f64> {
    const PULL: f64 = 1e-4;
    let q = 10f64.ln() / 400.0;
    let mut played: HashMap<&str, Vec<(&str, f64, f64)>> = HashMap::new();
    for r in results {
        let (wins, n) = (r.wins_a as f64, r.games as f64);
        played.entry(&r.a).or_default().push((&r.b, wins, n));
        played.entry(&r.b).or_default().push((&r.a, n - wins, n));
    }
    let mut rating: HashMap<String, f64> = names.iter().map(|n| (n.clone(), 0.0)).collect();
    for _ in 0..400 {
        for name in names.iter().filter(|n| *n != RANDOM) {
            let mine = rating[name];
            let (mut slope, mut curve) = (-PULL * mine, PULL);
            for (other, wins, n) in played.get(name.as_str()).into_iter().flatten() {
                let expected = 1.0 / (1.0 + 10f64.powf((rating[*other] - mine) / 400.0));
                slope += q * (wins - n * expected);
                curve += q * q * n * expected * (1.0 - expected);
            }
            *rating.get_mut(name).unwrap() += slope / curve;
        }
    }
    rating
}

/// The random bot, the top 2 copies, and 3 older ones whose ratings spread most
/// evenly between random and those two.
pub fn opponents(copies: &BTreeMap<String, Copy>) -> Vec<String> {
    let mut ranked: Vec<(&String, f64)> =
        copies.iter().filter(|(n, _)| *n != RANDOM).map(|(n, c)| (n, c.rating)).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut rest = ranked.split_off(TOP.min(ranked.len()));
    let ceiling = ranked.last().map_or(0.0, |r| r.1);
    let mut chosen = vec![RANDOM.to_string()];
    chosen.extend(ranked.iter().map(|r| r.0.clone()));
    let k = OLDER.min(rest.len());
    for i in 1..=k {
        let target = ceiling * i as f64 / (k + 1) as f64;
        let distance = |r: &(&String, f64)| (r.1 - target).abs();
        let at = (0..rest.len()).min_by(|&a, &b| distance(&rest[a]).total_cmp(&distance(&rest[b]))).unwrap();
        chosen.push(rest.remove(at).0.clone());
    }
    chosen
}
