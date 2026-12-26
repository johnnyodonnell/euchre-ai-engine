//! Small command-line helpers.

use std::io::Write;
use std::path::Path;

/// The value after `--name`, if present.
pub fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

/// A numeric flag with a default.
pub fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    match flag(args, name) {
        None => default,
        Some(v) => v.replace('_', "").parse().unwrap_or_else(|_| panic!("bad value for {name}: {v}")),
    }
}

/// A timestamped progress line (UTC).
pub fn log(msg: impl AsRef<str>) {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "[{:02}:{:02}:{:02}] {}", (t / 3600) % 24, (t / 60) % 60, t % 60, msg.as_ref());
    let _ = out.flush();
}

/// Write a file so that a crash leaves either the old one or the new one.
pub fn replace_file(path: &Path, write: impl FnOnce(&Path)) {
    let tmp = path.with_extension("tmp");
    write(&tmp);
    std::fs::File::open(&tmp).and_then(|f| f.sync_all()).unwrap_or_else(|e| panic!("save {tmp:?}: {e}"));
    std::fs::rename(&tmp, path).unwrap_or_else(|e| panic!("replace {path:?}: {e}"));
}

/// The hottest thermal sensor, in °C (0 if there's none to read).
pub fn hottest() -> f64 {
    let zones = std::fs::read_dir("/sys/class/thermal").into_iter().flatten().flatten();
    zones
        .filter_map(|z| std::fs::read_to_string(z.path().join("temp")).ok()?.trim().parse::<f64>().ok())
        .fold(0.0, f64::max)
        / 1000.0
}
