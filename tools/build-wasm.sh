#!/bin/sh
# Needs Zig (pip install ziglang, or any zig on PATH set through ZIG).
set -e
cd "$(dirname "$0")/.."
ZIG=${ZIG:-"python3 -m ziglang"}
mkdir -p build
$ZIG cc -target wasm32-freestanding -mcpu=generic+simd128 -O3 -ffast-math -fno-builtin -nostdlib \
  -Wl,--no-entry -Wl,--strip-all -o build/engine.wasm src/engine.c
ls -l build/engine.wasm | awk '{print "engine.wasm", $5, "bytes"}'
