//! euchre: trains the Euchre bot by self-play and measures it.
//!
//!   euchre train  --run DIR [--search a|b] [--from DIR] [--minutes N] [--seed N]
//!       start a run, or carry on with the one in DIR; --search tries every legal
//!       card in tricks 2 to 4; --from starts from another run's best copy, with a
//!       helper that sees every hand
//!   euchre match  A B [--games N] [--partner P] [--seed N]
//!       games to 10 between two teams; P sits across from A instead of a second A
//!   euchre export NETWORK FILE.onnx
//!       write a network for the browser
//!
//! A player is `random`, `yardstick` (rule-based, a solid casual player) or a
//! saved network (runs/x/snapshots/y.safetensors). With `:1000` after its name, a
//! network looks ahead on 1,000 deals before it plays a card, like the app's bots.

use std::path::Path;

use euchre_train::net::Io;
use euchre_train::play::{play_match, Player};
use euchre_train::util::{flag, num};
use euchre_train::{net, onnx, train};
use tch::Device;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    // The maths runs on the GPU. libtorch's CPU threads would only slow ours down.
    tch::set_num_threads(1);
    match words[..] {
        ["train", ..] => train::train(&args),
        ["match", a, b, ..] => versus(a, b, &args),
        ["export", network, file] => {
            onnx::write(&net::load(Path::new(network), "average", Device::Cpu), Path::new(file));
            println!("wrote {file}");
        }
        _ => {
            eprintln!("usage: euchre train | match | export (see the top of main.rs)");
            std::process::exit(2);
        }
    }
}

fn versus(a: &str, b: &str, args: &[String]) {
    let games: usize = num(args, "--games", 20_000);
    let io = Io::new(Device::cuda_if_available());
    let (pa, pb) = (Player::load(a, &io), Player::load(b, &io));
    let partner = flag(args, "--partner").map(|p| Player::load(&p, &io));
    let start = std::time::Instant::now();
    let wins = play_match(&io, [&pa, partner.as_ref().unwrap_or(&pa)], [&pb, &pb], games, num(args, "--seed", 1));
    let share = wins as f64 / games as f64;
    println!(
        "{a} wins {:.2}% of {games} games against {b} (± {:.2}) in {:.0} s",
        100.0 * share,
        196.0 * (share * (1.0 - share) / games as f64).sqrt(),
        start.elapsed().as_secs_f64()
    );
}
