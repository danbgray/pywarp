#!/usr/bin/env bash
# Build the simulator's wasm and print its size and SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."
rust=1.97.1   # pinned, so the same source gives the same bytes
limit=153600  # 150 KB gzipped

export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
rustup target add wasm32-unknown-unknown --toolchain "$rust" >/dev/null 2>&1
sysroot="$(rustc "+$rust" --print sysroot)"
# The file is public: keep this computer's folders out of it.
export RUSTFLAGS="--remap-path-prefix=$PWD=/pywarp --remap-path-prefix=$sysroot=/rust --remap-path-prefix=$HOME=/home"
cargo "+$rust" build ${CARGO_JOBS:+-j$CARGO_JOBS} --locked --profile wasm --target wasm32-unknown-unknown -p warp_sim

out="${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/wasm/warp_sim.wasm"
if grep -aqF -e "$HOME" -e "$(id -un)" "$out"; then
  echo "$out names this computer's folders" >&2
  exit 1
fi
gzipped="$(gzip -9nc "$out" | wc -c | tr -d ' ')"
echo "file    $out"
echo "bytes   $(wc -c < "$out" | tr -d ' ')"
echo "gzipped $gzipped"
echo "sha256  $(shasum -a 256 "$out" | cut -d' ' -f1)"
[ "$gzipped" -le "$limit" ] || { echo "over the limit of $limit bytes gzipped" >&2; exit 1; }
