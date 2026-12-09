#!/usr/bin/env sh
# Build the C++ physics core to WebAssembly and embed it into index.html.
set -e
cd "$(dirname "$0")"
emcc physics.cpp -O3 -flto -msimd128 -fno-exceptions -fno-rtti \
  -sSTANDALONE_WASM --no-entry -sINITIAL_MEMORY=33554432 \
  -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=65536 -o physics.wasm
python3 embed_wasm.py physics.wasm index.html
