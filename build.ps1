# Build the C++ physics core to WebAssembly and embed it into index.html.
# Needs Emscripten on PATH (run emsdk_env.ps1 first). Falls back to clang if emcc is missing.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (Get-Command emcc -ErrorAction SilentlyContinue) {
    emcc physics.cpp -O3 -flto -msimd128 -fno-exceptions -fno-rtti `
        -sSTANDALONE_WASM --no-entry -sINITIAL_MEMORY=33554432 `
        -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=65536 -o physics.wasm
} elseif (Get-Command clang -ErrorAction SilentlyContinue) {
    clang --target=wasm32 -O3 -nostdlib -mbulk-memory -fno-exceptions -fno-rtti `
        "-Wl,--no-entry" "-Wl,--export-dynamic" -o physics.wasm physics.cpp
} else {
    throw 'Neither emcc nor clang was found. Install emsdk (https://emscripten.org/docs/getting_started/downloads.html).'
}
python embed_wasm.py physics.wasm index.html
