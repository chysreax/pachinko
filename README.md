# Abyssal Lantern Reef: incremental 3D pachinko

A bioluminescent deep-sea pachinko board. Spores fall through glowing coral polyps,
crystal anemone bumpers, spinning kelp gates (×2 / ×3) and maelstrom vents that warp
balls back to the top at ×3 value, then land in tiered brine-pool buckets.

| File | What it is |
|---|---|
| `index.html` | The whole game: 3D scene, bridge to the physics core, incremental economy, Dev Mode. Includes a JS port of the physics so it runs with no build step. |
| `physics.cpp` | C++ physics core for WebAssembly (no libc, no malloc). |
| `build.ps1` / `build.sh` | `emcc` build, then embed the binary into `index.html`. |
| `embed_wasm.py` | Writes `physics.wasm` as base64 into the `<script id="physics-wasm">` tag. |

## Run it

Open `index.html` in Chrome or Edge. three.js, GSAP, lil-gui and stats.js load from
cdn.jsdelivr.net, so it needs an internet connection.

The physics backend is chosen in this order: embedded base64 WASM, then `./physics.wasm`
(only when served over http), then the JS fallback. The badge in the bottom-right corner
shows which one is running.

## Build the WASM core

```sh
emcc physics.cpp -O3 -flto -msimd128 -fno-exceptions -fno-rtti \
  -sSTANDALONE_WASM --no-entry -sINITIAL_MEMORY=33554432 \
  -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=65536 -o physics.wasm
python embed_wasm.py physics.wasm index.html
```

The output is a standalone reactor module with no JS glue. The loader stubs any WASI
imports the toolchain adds, calls `_initialize` if present, and reads the exported memory.

## Architecture and memory layout

All state lives in fixed-size static arrays in linear memory (struct of arrays). Nothing
is allocated at runtime. `ps_layout()` returns a `uint32[64]` table: capacities first,
then byte offsets of every shared array. The JS bridge builds its typed-array views from
that table, so only the C++ side decides the layout.

| Block | Type × count | Role |
|---|---|---|
| `bX bY bVX bVY bR bInvM bVal bGlow bAge` | `f32 × 8192` each | Ball state (hot loops touch only what they need) |
| `bTier bFlags bGates` | `u8 × 8192` | Tier, warped/split flags, bitmask of multiplier gates already passed |
| `cellCount cellStart sortedIdx` | `u32 × 1536`, `u32 × 1537`, `u16 × 8192` | Dynamic spatial hash (counting sort) |
| `colStart colItems` | `u32 × 1537`, `u16 × 16384` | Static collider bins (pegs < 0x4000 ≤ segments) |
| `ballMat` | `f32 × 8192 × 16` | **Instance matrices, written by C++, uploaded by WebGL as-is** |
| `ballCol pegCol` | `f32 × N × 3` | **Instance colours (HDR, drive the emissive glow)** |
| `gridOcc` | `u8 × 1536` | Per-cell occupancy, bound directly as an R8 `DataTexture` |
| `events` | `f32 × 1024 × 6` | `[type, x, y, a, b, c]` records for VFX and audio |
| `cfg` / `stats` | `f32 × 32` / `f32 × 16` | JS writes tuning values in; C++ writes telemetry out |
| `bucketCnt bucketSum` | `f32 × 16` | Per-step scoring totals; the economy reads these, not events, so nothing is lost if events overflow |

**Zero-copy rendering.** `ballMesh.instanceMatrix`, `ballMesh.instanceColor`, the peg and
bumper colour attributes, and the grid texture are all `Float32Array`/`Uint8Array`
views over the physics heap. Each frame sets `addUpdateRange(0, count * 16)` and
`needsUpdate`. No JS loop copies data and no garbage is created. Balls are
swap-removed so `[0, count)` stays dense and `mesh.count = count`. After every
`ps_step` the bridge checks whether `memory.buffer` was replaced (memory growth
detaches the old buffer). If it was, it rebuilds every view and re-points the
attributes.

**Spatial grid.** 32 × 48 cells of 0.75 units cover the board (x −12..12, y −18..18).
A cell is at least as large as the biggest ball diameter (0.66), so a 3 × 3 neighbourhood is
enough. Each sub-step rebuilds the grid with a counting sort: count, prefix sum, scatter.
Pairs are walked with a half stencil (same cell, then E, NW, N, NE), so each pair is tested
once. Static colliders are binned once into the same grid, with each AABB inflated
by the largest ball radius. Spinning and oscillating parts are binned by their whole
sweep circle. A ball therefore only tests the colliders listed in its own cell.

**Simulation step** (`ps_step(h, n)`: one boundary crossing per frame, `n` fixed
sub-steps of `h = 1/240 s` by default):
kinematics (rotors spin, paddles oscillate with `θ = base + A sin(ωt + φ)`) → integrate
(gravity, wells with radial pull and swirl, drag, speed clamp) → rebuild grid →
ball-ball impulses (mass-weighted, restitution) → static contacts (circle-circle for pegs
and bumpers; circle-capsule for walls, rotors and paddles, using the surface velocity
`ω × r` of moving parts) → score buckets and cull. Peg Overcharge runs inside the
contact pass: a radial impulse through the grid, then nearest-neighbour chain lightning.

**Libraries.** three.js r170 (`InstancedMesh`, `EffectComposer` + `UnrealBloomPass` +
`OutputPass`, `OrbitControls`, `RoomEnvironment` PMREM), GSAP (UI and camera effects),
lil-gui (Dev panel) and stats.js (FPS / ms / custom PHYS-ms panel). Audio is generated with
Web Audio: plinks on a pentatonic scale that climb in pitch with recent hit density,
bumper bloops, gate bells, warp sweeps, shock bursts and a filtered drone. If GSAP, lil-gui
or stats.js fail to load, the game still runs with simpler fallbacks.

## Gameplay

* **Lumens (ℓ)** come from every bounce (ball value × 0.1 × Bioluminescence) and every
  bucket (ball value × bucket multiplier × Brine Pressure). Both are multiplied by
  prestige and Fever.
* **Upgrades:** Spore Vents (auto-dropper), Pearl Forge (five ball tiers: heavier
  Nautilus Glass, dense Abyssal Iron, and Mitosis / Leviathan balls that split on
  bumpers), Bioluminescence, Brine Pressure, Peg Overcharge (shockwave chance plus
  multi-hop chain lightning), and Multiball Fever (a meter filled by bucket hits; while
  active, drops ×6 and value is multiplied).
* **Ascension** at 1M run earnings: Abyssal Pearls give +25% permanent value each, and
  every ascension adds a board mutation: maelstrom vent → tidal paddles and trench gate →
  twin vents with +1× gates → ×40 jackpot bucket → anemone bloom → drifting reef.
* Controls: click the board to drop at that spot, hold DROP or Space to stream, M to mute,
  `~` for Dev Mode.

## Dev Mode (`~` or the DEV button)

Telemetry (FPS, frame ms, physics ms, balls, grid cells used, max balls per cell,
contacts, events, draw calls, triangles), a physics sandbox (gravity X/Y, restitution,
bumper kick, friction, time scale 0.1–10×, sub-step rate), visualizers (spatial-grid
heatmap, hitbox wireframes, ball hitbox rings, bloom), economy cheats (+1K / +1M / +1B,
unlock all, trigger Fever, force Ascend, reset save), a stress spawner (100 / 1,000 /
5,000 balls, plus a 5-second benchmark), and a WASM ⇄ JS backend switch.
