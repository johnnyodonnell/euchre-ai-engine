//! Looking ahead before playing a card. The method is called IIMC (Imperfect
//! Information Monte Carlo):
//!
//!   1. List every hand that each other player could hold.
//!   2. Weigh each one by how likely the network would have been to do everything
//!      that this player did with it.
//!   3. Draw deals from those lists.
//!   4. Play every legal card out on every deal, with everyone making the
//!      network's favourite moves and seeing only their own cards.
//!   5. Take the card with the best average, if it's clearly ahead of the
//!      network's own pick.
//!
//! `Search` doesn't run the network itself. It hands out positions (`batch`) and
//! takes back the network's scores for them (`answer`). So the trainer can run
//! the network on its GPU, and the app in the browser.
//!
//! It only looks ahead in tricks 2 to 4. For any other move, it gives the
//! network's favourite (training/README.md explains why).

use std::collections::HashMap;

use crate::cards::*;
use crate::encode::{encode, PACKED};
use crate::hand::*;
use crate::rng::Rng;
use crate::settled::settled_points;

/// The deals are drawn and played out in rounds, so that a search can stop early. The
/// first round has this many, and each of the others as many as all before it.
const FIRST_ROUND: usize = 100;
/// Forget a hand that is this much less likely than the player's likeliest one.
const UNLIKELY: f64 = 1e-6;
/// Give up on finding another deal after this many tries.
const TRIES: usize = 1_000_000;

/// How someone chooses their moves: so much of the time it's the network's
/// favourite, so much it's drawn from the network's odds, and so much it's any
/// legal move.
struct Habit {
    favourite: f64,
    odds: f64,
    any: f64,
}

const BOT: Habit = Habit { favourite: 0.9, odds: 0.099, any: 0.001 };
const PERSON: Habit = Habit { favourite: 0.0, odds: 0.9, any: 0.1 };
/// Scores this close to the best one count as favourites too: rounding can swap them.
const TIE: f32 = 0.1;

pub struct Search {
    /// The hand, with only what the player to act knows.
    at: Hand,
    moves: Vec<u8>,
    /// The network's own pick, by its place in `moves`.
    own: usize,
    /// How many deals to try.
    deals: usize,
    /// The seats where a person plays, a bit for each.
    people: u8,
    rng: Rng,
    stage: Stage,
    batch: Vec<u8>,

    steps: Vec<Step>,
    others: Vec<Other>,
    /// The deals drawn so far. Many come up more than once, so these are numbers
    /// that `found` gave them.
    drawn: Vec<u32>,
    found: HashMap<[u32; 3], u32>,
    /// How many of the drawn deals are played out.
    counted: usize,
    /// The points that each move makes on each deal found, for the player's team.
    points: Vec<i8>,
    /// Hands still being played out, and where their points go.
    live: Vec<(usize, Hand)>,
    /// The legal moves in each position of the batch, while playing out.
    legal: Vec<u64>,
    /// The network's favourite in every position met while playing out, because many
    /// come up again. None while it's in the batch.
    favourites: HashMap<[u8; PACKED], Option<u8>>,
}

/// What the network is judging.
enum Stage {
    /// The position itself.
    Own,
    /// The others' first, second, ... moves with each hand they could hold.
    Guess(usize),
    /// The hands being played out.
    PlayOut,
    Done,
}

impl Search {
    /// Find a move for the player to act. Only their own cards and what everyone
    /// has seen are used, so `at` can be the whole hand or just what they know.
    pub fn new(at: &Hand, deals: usize, people: u8, seed: u64) -> Search {
        let mut known = at.clone();
        for seat in 0..4 {
            if seat != at.to_act as usize {
                known.hands[seat] = 0;
            }
        }
        if at.dealer != at.to_act {
            known.discard = NO_CARD;
        }
        let legal = at.legal();
        Search {
            at: known,
            moves: (0..MOVES as u8).filter(|&mv| legal >> mv & 1 == 1).collect(),
            own: 0,
            deals,
            people,
            rng: Rng::new(seed),
            stage: Stage::Own,
            batch: encode(at).to_vec(),
            steps: Vec::new(),
            others: Vec::new(),
            drawn: Vec::new(),
            found: HashMap::new(),
            counted: 0,
            points: Vec::new(),
            live: Vec::new(),
            legal: Vec::new(),
            favourites: HashMap::new(),
        }
    }

    /// Whether a bot thinks ahead here, or just plays the network's favourite.
    pub fn looks_ahead(at: &Hand) -> bool {
        at.phase == Phase::Play && (1..=3).contains(&at.tricks_played) && at.legal().count_ones() > 1
    }

    /// Positions for the network to judge, `PACKED` bytes each (see `encode`).
    /// When there are none left, the search is over.
    pub fn batch(&self) -> &[u8] {
        &self.batch
    }

    /// The network's scores for the positions in `batch`, `MOVES` for each.
    pub fn answer(&mut self, scores: &[f32]) {
        assert_eq!(scores.len() * PACKED, self.batch.len() * MOVES, "scores for every position");
        let batch = std::mem::take(&mut self.batch);
        match self.stage {
            Stage::Own => {
                let favourite = favourite(scores, self.at.legal());
                self.own = self.moves.iter().position(|&mv| mv == favourite).unwrap();
                if self.deals == 0 || !Search::looks_ahead(&self.at) {
                    self.stage = Stage::Done;
                    return;
                }
                self.steps = steps(&self.at);
                self.others = others(&self.at, &self.steps);
                self.guess(0);
            }
            Stage::Guess(n) => {
                self.weigh(n, scores);
                self.guess(n + 1);
            }
            Stage::PlayOut => {
                let positions = batch.as_chunks().0.iter().zip(self.legal.drain(..));
                for ((position, legal), scores) in positions.zip(scores.chunks_exact(MOVES)) {
                    self.favourites.insert(*position, Some(favourite(scores, legal)));
                }
                self.play_on();
            }
            Stage::Done => {}
        }
    }

    /// Stop now. Deals that aren't played out yet don't count.
    pub fn stop(&mut self) {
        self.drawn.truncate(self.counted);
        self.batch.clear();
        self.live.clear();
        self.stage = Stage::Done;
    }

    /// How many deals it has tried.
    pub fn tried(&self) -> usize {
        self.counted
    }

    /// The move to make: the one with the best average, if it leads the network's
    /// own pick by at least one standard error.
    pub fn best(&self) -> u8 {
        let n = self.counted as f64;
        let lead = |m: usize| {
            let (mut sum, mut squares) = (0.0, 0.0);
            for &deal in &self.drawn[..self.counted] {
                let points = &self.points[deal as usize * self.moves.len()..][..self.moves.len()];
                let x = (points[m] - points[self.own]) as f64;
                sum += x;
                squares += x * x;
            }
            let mean = sum / n;
            (mean, ((squares / n - mean * mean).max(0.0) / n).sqrt())
        };
        let mut best = (self.own, 0.0);
        for m in 0..self.moves.len() {
            let (mean, error) = lead(m);
            if mean > best.1 && mean > error {
                best = (m, mean);
            }
        }
        self.moves[best.0]
    }

    /// Ask what the others would have done on their nth move with each hand they
    /// could hold. Once there are no more moves to ask about, start on the deals.
    fn guess(&mut self, first: usize) {
        for n in first.. {
            if self.others.iter().all(|o| o.acts.len() <= n) {
                break;
            }
            for o in &self.others {
                let Some(&step) = o.acts.get(n) else { continue };
                for c in &o.could {
                    let h = o.view(&self.steps[step].hand, c);
                    if h.legal().count_ones() > 1 {
                        self.batch.extend(encode(&h));
                    }
                }
            }
            if !self.batch.is_empty() {
                self.stage = Stage::Guess(n);
                return;
            }
        }
        self.others.sort_by(|a, b| a.rank().total_cmp(&b.rank()));
        self.others.iter_mut().for_each(Other::add_up);
        self.stage = Stage::PlayOut;
        self.play_on();
    }

    /// Weigh the hands by what the others did on their nth move.
    fn weigh(&mut self, n: usize, scores: &[f32]) {
        let mut scores = scores.chunks_exact(MOVES);
        for o in &mut self.others {
            let Some(&step) = o.acts.get(n) else { continue };
            let Step { hand, mv } = &self.steps[step];
            let habit = if self.people >> o.seat & 1 == 1 { PERSON } else { BOT };
            let mut next = Vec::with_capacity(o.could.len());
            for c in std::mem::take(&mut o.could) {
                let h = o.view(hand, &c);
                let legal = h.legal();
                if legal.count_ones() == 1 {
                    next.push(c); // they had no choice
                    continue;
                }
                let chance = chances(&habit, scores.next().expect("scores for every hand"), legal);
                if h.phase != Phase::Discard {
                    next.push(Could { chance: c.chance * chance(*mv), ..c });
                    continue;
                }
                // The discard is face down, so it can be any of the six cards.
                for mv in cards(legal as u32) {
                    let discard = relative(mv, h.trump);
                    let kept = h.hands[o.seat] & !(1 << discard);
                    if o.fits(kept) {
                        next.push(Could { dealt: c.dealt, kept, discard, chance: c.chance * chance(mv) });
                    }
                }
            }
            let top = next.iter().map(|c| c.chance).fold(0.0, f64::max);
            next.retain(|c| c.chance > top * UNLIKELY);
            o.could = next;
        }
    }

    /// Play the live hands on until the network has to judge new positions. When
    /// they're all finished, start the next round of deals.
    fn play_on(&mut self) {
        loop {
            self.live.retain_mut(|(slot, h)| {
                while let Some(legal) = h.next_choice() {
                    let position = encode(h);
                    match self.favourites.get(&position) {
                        Some(Some(mv)) => h.apply(*mv),
                        Some(None) => return true,
                        None => {
                            if let Some(points) = settled_points(h) {
                                h.points = points;
                                break;
                            }
                            self.batch.extend(position);
                            self.legal.push(legal);
                            self.favourites.insert(position, None);
                            return true;
                        }
                    }
                }
                self.points[*slot] = h.points_for(self.at.to_act);
                false
            });
            if !self.batch.is_empty() {
                return;
            }
            self.counted = self.drawn.len();
            if self.counted >= self.deals || !self.next_round() {
                return self.stop();
            }
        }
    }

    /// Draw some more deals, and make every legal move on the new ones. False if
    /// no deal turns up.
    fn next_round(&mut self) -> bool {
        let round = self.drawn.len().max(FIRST_ROUND);
        for _ in 0..round.min(self.deals - self.drawn.len()) {
            let Some(deal) = self.draw() else { return false };
            let new = self.found.len() as u32;
            let number = *self.found.entry(deal.map(|c| c.kept | (c.discard as u32) << 24)).or_insert(new);
            self.drawn.push(number);
            if number < new {
                continue;
            }
            let mut hand = self.at.clone();
            for (o, c) in self.others.iter().zip(&deal) {
                hand.hands[o.seat] = c.kept & !self.at.played[o.seat];
                if c.discard != NO_CARD {
                    hand.discard = c.discard;
                }
            }
            for &mv in &self.moves {
                let mut hand = hand.clone();
                hand.apply(mv);
                self.live.push((self.points.len(), hand));
                self.points.push(0);
            }
        }
        true
    }

    /// Draw one hand for each of the others: as likely as the lists say, and with
    /// no card in two hands.
    fn draw(&mut self) -> Option<[Could; 3]> {
        let [a, b, c] = &self.others[..] else { unreachable!("three others") };
        for _ in 0..TRIES {
            let (x, y) = (a.pick(&mut self.rng)?, b.pick(&mut self.rng)?);
            if x.dealt & y.dealt != 0 {
                continue;
            }
            // Deal the third player any cards that are left, and keep the deal as
            // often as they'd have done what they did with them.
            let mut left = c.unseen & !x.dealt & !y.dealt;
            let mut z = c.shown;
            for _ in 0..c.need {
                let card = 1 << self.rng.pick_bit(left as u64);
                left ^= card;
                z |= card;
            }
            match c.share.get(&z) {
                Some(&share) if self.rng.unit() < share => {
                    return Some([x, y, Could { dealt: z, kept: z, discard: NO_CARD, chance: share }]);
                }
                _ => {}
            }
        }
        None
    }
}

/// A position as everyone saw it, and the move made there.
struct Step {
    hand: Hand,
    mv: u8,
}

/// How the hand went so far. Nobody's cards are filled in.
fn steps(at: &Hand) -> Vec<Step> {
    let mut steps = Vec::new();
    let mut h = Hand::new([0; 4], at.upcard, at.dealer);
    let call = ORDER_UP + (at.trump ^ suit(at.upcard)) + if at.alone { ALONE } else { 0 };
    for mv in std::iter::repeat_n(PASS, at.turn as usize).chain([call]) {
        steps.push(Step { hand: h.clone(), mv });
        h.apply(mv);
    }
    if h.phase == Phase::Discard {
        steps.push(Step { hand: h.clone(), mv: NO_CARD }); // face down
        h.start_play();
    }
    for trick in at.past[..at.tricks_played as usize].iter().chain([&at.trick]) {
        for _ in 0..h.players() {
            let card = trick.cards[h.to_act as usize];
            if card == NO_CARD {
                break;
            }
            steps.push(Step { hand: h.clone(), mv: relative(card, h.trump) });
            h.play(card);
        }
    }
    steps
}

/// One of the three other players.
struct Other {
    seat: usize,
    /// Which steps were theirs.
    acts: Vec<usize>,
    /// Whether they're the dealer and picked up the upcard.
    took: bool,
    played: u32,
    /// Suits they've shown they're out of, as cards.
    out_of: u32,
    /// The cards they were dealt that everyone has seen.
    shown: u32,
    /// The other cards they were dealt are among these, and how many there are.
    unseen: u32,
    need: u32,
    /// The hands they could have.
    could: Vec<Could>,
    /// For drawing from `could`: the chances added up, and each hand's chance as a
    /// share of the likeliest one's.
    sums: Vec<f64>,
    share: HashMap<u32, f64>,
}

/// A hand that someone could have.
#[derive(Clone, Copy)]
struct Could {
    dealt: u32,
    /// The five cards they played with. Different if they picked up the upcard.
    kept: u32,
    discard: u8,
    /// How likely they were to do what they did with it, against the other hands.
    chance: f64,
}

/// The other players, with every hand they could have been dealt.
fn others(at: &Hand, steps: &[Step]) -> Vec<Other> {
    let me = at.to_act as usize;
    let mut seen = at.hands[me] | 1 << at.upcard | at.played.iter().fold(0, |all, p| all | p);
    if at.discard != NO_CARD {
        seen |= 1 << at.discard; // my own
    }
    let unseen = FULL & !seen;
    let mut others = Vec::new();
    for seat in (0..4).filter(|&seat| seat != me) {
        let took = at.picked_up && seat == at.dealer as usize;
        let shown = at.played[seat] & if took { !(1 << at.upcard) } else { FULL };
        let mut o = Other {
            seat,
            acts: (0..steps.len()).filter(|&i| steps[i].hand.to_act as usize == seat).collect(),
            took,
            played: at.played[seat],
            out_of: (0..4).filter(|s| at.voids[seat] >> s & 1 == 1).fold(0, |all, s| all | suit_mask(s, at.trump)),
            shown,
            unseen,
            need: 5 - shown.count_ones(),
            could: Vec::new(),
            sums: Vec::new(),
            share: HashMap::new(),
        };
        // Someone who picked up may have discarded their last card of a suit.
        let from = if took { unseen } else { unseen & !o.out_of };
        choose(from, o.need, shown, &mut |dealt| {
            o.could.push(Could { dealt, kept: dealt, discard: NO_CARD, chance: 1.0 });
        });
        others.push(o);
    }
    others
}

/// Every way to add `n` of these cards to a hand.
fn choose(mut from: u32, n: u32, hand: u32, each: &mut impl FnMut(u32)) {
    if n == 0 {
        return each(hand);
    }
    while from.count_ones() >= n {
        let card = from & from.wrapping_neg();
        from ^= card;
        choose(from, n - 1, hand | card, each);
    }
}

impl Other {
    /// An earlier position as this player saw it, if they had this hand.
    fn view(&self, at: &Hand, c: &Could) -> Hand {
        let mut h = at.clone();
        h.hands[self.seat] = match h.phase {
            Phase::Bid1 | Phase::Bid2 => c.dealt,
            Phase::Discard => c.dealt | 1 << h.upcard,
            _ => {
                h.discard = c.discard;
                c.kept & !h.played[self.seat]
            }
        };
        h
    }

    /// Whether they could have played as they did with these five cards.
    fn fits(&self, kept: u32) -> bool {
        self.played & !kept == 0 && kept & !self.played & self.out_of == 0
    }

    /// The order for drawing. The third hand is looked up by the cards dealt, so a
    /// player who picked up goes first. The one whose hands are the most alike in
    /// chance goes last, because that wastes the fewest tries.
    fn rank(&self) -> f64 {
        let (sum, top) = self.could.iter().fold((0.0, 0.0), |(sum, top), c| (sum + c.chance, c.chance.max(top)));
        if self.took { -1.0 } else { sum / top / ways(self.unseen.count_ones(), self.need) }
    }

    /// Get ready to draw.
    fn add_up(&mut self) {
        let top = self.could.iter().map(|c| c.chance).fold(0.0, f64::max);
        let mut sum = 0.0;
        for c in &self.could {
            sum += c.chance;
            self.sums.push(sum);
            self.share.insert(c.dealt, c.chance / top);
        }
    }

    /// One of their hands, the likelier ones more often.
    fn pick(&self, rng: &mut Rng) -> Option<Could> {
        let at = rng.unit() * self.sums.last()?;
        let i = self.sums.partition_point(|&sum| sum <= at);
        self.could.get(i).or(self.could.last()).copied()
    }
}

/// How many ways there are to choose k of n cards.
fn ways(n: u32, k: u32) -> f64 {
    (0..k).map(|i| (n - i) as f64 / (i + 1) as f64).product()
}

/// The legal move with the highest score.
fn favourite(scores: &[f32], legal: u64) -> u8 {
    let mut best = legal.trailing_zeros() as usize;
    for mv in best + 1..MOVES {
        if legal >> mv & 1 == 1 && scores[mv] > scores[best] {
            best = mv;
        }
    }
    best as u8
}

/// How likely someone with this habit is to make each legal move.
fn chances<'a>(habit: &'a Habit, scores: &'a [f32], legal: u64) -> impl Fn(u8) -> f64 + 'a {
    let best = scores[favourite(scores, legal) as usize];
    let weight = move |mv: usize| ((scores[mv] - best) as f64).exp();
    let total: f64 = (0..MOVES).filter(|&mv| legal >> mv & 1 == 1).map(weight).sum();
    move |mv| {
        let mv = mv as usize;
        let favourite = if scores[mv] >= best - TIE { habit.favourite } else { 0.0 };
        favourite + habit.odds * weight(mv) / total + habit.any / legal.count_ones() as f64
    }
}
