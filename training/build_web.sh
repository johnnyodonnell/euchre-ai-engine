#!/usr/bin/env bash
# Compile the bots for the browser and put them in the app. Run this after any change to
# euchre_core or euchre_web that the app should get. It needs Rust's browser target:
# rustup target add wasm32-unknown-unknown
set -euo pipefail
cd "$(dirname "$0")"

build() { # processor features, name in the app
  RUSTFLAGS="-C target-feature=$1" cargo build --profile web -p euchre_web --target wasm32-unknown-unknown
  install -m 644 target/wasm32-unknown-unknown/web/euchre_web.wasm "../src/engine/$2"
}
build +simd128 search.wasm
# About 1.4 times as fast, but not every browser can run it.
build +simd128,+relaxed-simd search-fast.wasm
