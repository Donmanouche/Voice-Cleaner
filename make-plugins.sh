#!/bin/sh
# Builds the program and both plugins, and puts them in the folder "dist":
#   dist/Voice Cleaner.clap    dist/Voice Cleaner.vst3    dist/voice-cleaner
# Nothing is installed. To use the plugins, copy them to ~/.clap and ~/.vst3.
set -e
cd "$(dirname "$0")"
cargo build --release
out="${CARGO_TARGET_DIR:-target}/release"
inside="dist/Voice Cleaner.vst3/Contents/x86_64-linux"
mkdir -p "$inside"
# "install" puts a new file in place, so a music program using the old one is not disturbed.
install -m 755 "$out/libvoice_cleaner.so" "$inside/Voice Cleaner.so"
install -m 755 "$out/libvoice_cleaner.so" "dist/Voice Cleaner.clap"
install -m 755 "$out/voice-cleaner" "dist/voice-cleaner"
ls -l dist "$inside"
