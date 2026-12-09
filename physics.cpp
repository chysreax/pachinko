// =============================================================================
//  ABYSSAL LANTERN REEF — pachinko physics core (C++ -> WebAssembly)
//
//  * Struct-of-arrays storage in static linear memory (no malloc, no libc).
//  * Fixed-timestep sub-stepping, driven by one ps_step() call per frame.
//  * Dynamic broadphase: uniform spatial hash grid rebuilt every sub-step with a
//    counting sort (cellCount -> prefix sum -> sorted indices). Half-stencil
//    neighbour walk, so every pair is tested once.
//  * Static broadphase: pegs / bumpers / walls / rotors / paddles are binned
//    once into the same grid (AABB inflated by the largest ball radius), so a
//    ball tests only the colliders listed in its own cell.
//  * Narrowphase: circle-circle (ball-ball, ball-peg) and circle-capsule
//    (walls, spinning gates, oscillating paddles) with restitution, Coulomb-ish
//    tangential friction and kinematic surface velocity (omega x r).
//  * Render outputs (instance matrices, instance colours, grid occupancy) are
//    written straight into linear memory so JS hands the same bytes to WebGL.
//
//  Build (Emscripten, standalone reactor module, no JS glue):
//    emcc physics.cpp -O3 -flto -msimd128 -fno-exceptions -fno-rtti \
//      -sSTANDALONE_WASM --no-entry -sINITIAL_MEMORY=33554432 \
//      -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=65536 -o physics.wasm
//
//  The same file also builds with plain clang (freestanding):
//    clang --target=wasm32 -O3 -nostdlib -mbulk-memory -fno-exceptions -fno-rtti \
//      -Wl,--no-entry -Wl,--export-dynamic -o physics.wasm physics.cpp
//  (-mbulk-memory lowers the zeroing loops to memory.fill, so no memset import.)
// =============================================================================

#include <stdint.h>

#if defined(__EMSCRIPTEN__)
  #include <emscripten/emscripten.h>
  #define PS_API extern "C" EMSCRIPTEN_KEEPALIVE
#else
  #define PS_API extern "C" __attribute__((used, visibility("default")))
#endif

#define A16 __attribute__((aligned(16)))

// ----------------------------------------------------------------------------
//  Capacities and grid geometry (must match the JS bridge's expectations; the
//  bridge reads them back from the layout table, so only the C++ side decides).
// ----------------------------------------------------------------------------
enum : int {
  LAYOUT_VERSION = 3,
  MAX_BALLS      = 8192,
  MAX_PEGS       = 1024,
  MAX_SEGS       = 128,
  MAX_WELLS      = 8,
  MAX_BUCKETS    = 16,
  MAX_TIERS      = 8,
  MAX_EVENTS     = 1024,
  EVENT_STRIDE   = 6,
  GRID_W         = 32,
  GRID_H         = 48,
  GRID_CELLS     = GRID_W * GRID_H,
  MAX_COL_REFS   = 16384,
  SEG_REF        = 0x4000,      // collider ref >= SEG_REF -> segment index
  CFG_SIZE       = 32,
  STATS_SIZE     = 16,
  LAYOUT_SIZE    = 64,
  MAX_SHOCKS_PER_STEP = 16,
  MAX_CHAIN      = 8,
};

static const float CELL      = 0.75f;
static const float INV_CELL  = 1.0f / 0.75f;
static const float GRID_X0   = -12.0f;
static const float GRID_Y0   = -18.0f;
static const float STATIC_MARGIN = 0.45f;   // >= largest ball radius

// Config slots (JS writes these floats directly into linear memory).
enum Cfg : int {
  CFG_GX, CFG_GY, CFG_BALL_E, CFG_PEG_E, CFG_BUMPER_KICK, CFG_FRICTION, CFG_DRAG,
  CFG_MAX_SPEED, CFG_OC_CHANCE, CFG_OC_RADIUS, CFG_OC_FORCE, CFG_CHAIN_N,
  CFG_CHAIN_R, CFG_WELL_MULT, CFG_BUMPER_VALUE, CFG_CHAIN_VALUE, CFG_BUCKET_Y,
  CFG_DROP_X0, CFG_DROP_X1, CFG_DROP_Y, CFG_KILL_Y, CFG_HIT_SPEED, CFG_GLOW_DECAY,
  CFG_BALL_Z, CFG_MAX_AGE, CFG_WALL_X,
};

// Stats slots (C++ writes, JS reads after every ps_step).
enum Stat : int {
  ST_BALLS, ST_OCC_CELLS, ST_OCC_MAX, ST_BALL_CONTACTS, ST_STATIC_CONTACTS,
  ST_PEG_VALUE, ST_EVENTS, ST_EVENTS_DROPPED, ST_SHOCKS, ST_SIM_TIME,
  ST_SPAWNED, ST_KILLED, ST_SUBSTEPS, ST_COL_REFS,
};

enum Event : int {
  EV_PEG = 1, EV_BUMPER, EV_GATE, EV_WARP, EV_BUCKET, EV_SHOCK, EV_ARC, EV_SPLIT,
};

enum PegType : int { PEG_NORMAL = 0, PEG_BUMPER = 1 };
enum SegKind : int { SEG_STATIC = 0, SEG_ROTOR = 1, SEG_PADDLE = 2 };
enum BallFlag : int { BF_WARPED = 1, BF_SPLIT = 2 };
enum TierFlag : int { TF_SPLIT = 1 };

// ----------------------------------------------------------------------------
//  Linear-memory state (struct of arrays)
// ----------------------------------------------------------------------------
// Balls
static float   bX[MAX_BALLS] A16, bY[MAX_BALLS] A16, bVX[MAX_BALLS] A16, bVY[MAX_BALLS] A16;
static float   bR[MAX_BALLS] A16, bInvM[MAX_BALLS] A16, bVal[MAX_BALLS] A16;
static float   bGlow[MAX_BALLS] A16, bAge[MAX_BALLS] A16;
static uint8_t bTier[MAX_BALLS] A16, bFlags[MAX_BALLS] A16, bGates[MAX_BALLS] A16;
static uint16_t bCell[MAX_BALLS] A16;
static uint16_t sortedIdx[MAX_BALLS] A16;
static uint32_t cellStart[GRID_CELLS + 1] A16;
static uint32_t cellCount[GRID_CELLS] A16;
static uint8_t  gridOcc[GRID_CELLS] A16;

// Render outputs (zero-copy: JS wraps these as InstancedBufferAttributes)
static float ballMat[MAX_BALLS * 16] A16;
static float ballCol[MAX_BALLS * 3] A16;
static float pegCol[MAX_PEGS * 3] A16;

// Pegs + bumpers
static float   pX[MAX_PEGS] A16, pY[MAX_PEGS] A16, pR[MAX_PEGS] A16, pGlow[MAX_PEGS] A16;
static float   pBaseR[MAX_PEGS] A16, pBaseG[MAX_PEGS] A16, pBaseB[MAX_PEGS] A16;
static uint8_t pType[MAX_PEGS] A16;

// Capsule segments: static walls, rotors (spinning gates), paddles (flippers)
static float sAX[MAX_SEGS] A16, sAY[MAX_SEGS] A16, sBX[MAX_SEGS] A16, sBY[MAX_SEGS] A16;
static float sRad[MAX_SEGS] A16, sE[MAX_SEGS] A16, sCX[MAX_SEGS] A16, sCY[MAX_SEGS] A16;
static float sHalf[MAX_SEGS] A16, sAng[MAX_SEGS] A16, sOmega[MAX_SEGS] A16;
static float sBase[MAX_SEGS] A16, sAmp[MAX_SEGS] A16, sFreq[MAX_SEGS] A16, sPhase[MAX_SEGS] A16;
static float sMult[MAX_SEGS] A16, sGlow[MAX_SEGS] A16;
static uint8_t sKind[MAX_SEGS] A16, sGate[MAX_SEGS] A16;

// Gravity wells
static float wX[MAX_WELLS] A16, wY[MAX_WELLS] A16, wStr[MAX_WELLS] A16, wInf[MAX_WELLS] A16, wHor[MAX_WELLS] A16;

// Buckets
static float bucketEdge[MAX_BUCKETS + 1] A16;
static float bucketCnt[MAX_BUCKETS] A16, bucketSum[MAX_BUCKETS] A16;

// Ball tiers
static float tR[MAX_TIERS], tInvM[MAX_TIERS], tVal[MAX_TIERS], tCR[MAX_TIERS], tCG[MAX_TIERS], tCB[MAX_TIERS];
static uint8_t tFlags[MAX_TIERS];

// Static collider grid
static uint32_t colStart[GRID_CELLS + 1] A16;
static uint16_t colItems[MAX_COL_REFS] A16;

// Shared control blocks
static float    events[MAX_EVENTS * EVENT_STRIDE] A16;
static float    cfg[CFG_SIZE] A16;
static float    stats[STATS_SIZE] A16;
static float    gridInfo[4] A16;
static uint32_t layout[LAYOUT_SIZE] A16;

static int nBalls = 0, nPegs = 0, nSegs = 0, nWells = 0, nBuckets = 0, nEvents = 0;
static int shocksThisStep = 0, nGates = 0;
static float simTime = 0.0f;
static uint32_t rngState = 0x9E3779B9u;

// ----------------------------------------------------------------------------
//  Freestanding math helpers (compile to single wasm instructions or a few ops)
// ----------------------------------------------------------------------------
static inline float fsqrt(float x) { return __builtin_sqrtf(x); }
static inline float fabsf_(float x) { return x < 0.f ? -x : x; }
static inline float fminf_(float a, float b) { return a < b ? a : b; }
static inline float fmaxf_(float a, float b) { return a > b ? a : b; }
static inline float fclamp(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static inline int   iclamp(int x, int a, int b) { return x < a ? a : (x > b ? b : x); }

// Parabolic sine with one refinement pass, |err| < 0.001 — plenty for kinematics.
static inline float fsin(float x) {
  const float TWO_PI = 6.28318530718f, INV_TWO_PI = 0.159154943092f;
  x = x - TWO_PI * __builtin_floorf(x * INV_TWO_PI + 0.5f);
  float y = 1.27323954474f * x - 0.405284735f * x * fabsf_(x);
  return 0.225f * (y * fabsf_(y) - y) + y;
}
static inline float fcos(float x) { return fsin(x + 1.57079632679f); }

static inline float frand() {               // xorshift32 -> [0,1)
  rngState ^= rngState << 13; rngState ^= rngState >> 17; rngState ^= rngState << 5;
  return (float)(rngState >> 8) * (1.0f / 16777216.0f);
}

static inline int cellX(float x) { return iclamp((int)((x - GRID_X0) * INV_CELL), 0, GRID_W - 1); }
static inline int cellY(float y) { return iclamp((int)((y - GRID_Y0) * INV_CELL), 0, GRID_H - 1); }

static inline void emit(int type, float x, float y, float a, float b, float c) {
  if (nEvents >= MAX_EVENTS) { stats[ST_EVENTS_DROPPED] += 1.f; return; }
  float* e = &events[nEvents * EVENT_STRIDE];
  e[0] = (float)type; e[1] = x; e[2] = y; e[3] = a; e[4] = b; e[5] = c;
  ++nEvents;
}

// ----------------------------------------------------------------------------
//  Setup API
// ----------------------------------------------------------------------------
static void setDefaults() {
  cfg[CFG_GX] = 0.f;            cfg[CFG_GY] = -18.f;
  cfg[CFG_BALL_E] = 0.55f;      cfg[CFG_PEG_E] = 0.5f;
  cfg[CFG_BUMPER_KICK] = 9.f;   cfg[CFG_FRICTION] = 0.04f;
  cfg[CFG_DRAG] = 0.02f;        cfg[CFG_MAX_SPEED] = 38.f;
  cfg[CFG_OC_CHANCE] = 0.f;     cfg[CFG_OC_RADIUS] = 1.8f;
  cfg[CFG_OC_FORCE] = 9.f;      cfg[CFG_CHAIN_N] = 2.f;
  cfg[CFG_CHAIN_R] = 2.4f;      cfg[CFG_WELL_MULT] = 3.f;
  cfg[CFG_BUMPER_VALUE] = 5.f;  cfg[CFG_CHAIN_VALUE] = 0.5f;
  cfg[CFG_BUCKET_Y] = -12.8f;   cfg[CFG_DROP_X0] = -6.f;
  cfg[CFG_DROP_X1] = 6.f;       cfg[CFG_DROP_Y] = 13.8f;
  cfg[CFG_KILL_Y] = -17.f;      cfg[CFG_HIT_SPEED] = 0.6f;
  cfg[CFG_GLOW_DECAY] = 3.5f;   cfg[CFG_BALL_Z] = 0.f;
  cfg[CFG_MAX_AGE] = 90.f;      cfg[CFG_WALL_X] = 9.f;
  for (int t = 0; t < MAX_TIERS; ++t) {
    tR[t] = 0.22f; tInvM[t] = 1.f; tVal[t] = 1.f; tCR[t] = tCG[t] = tCB[t] = 1.f; tFlags[t] = 0;
  }
}

PS_API uint32_t* ps_layout() {
  uint32_t* L = layout;
  L[0]  = 0x48434150u;            // 'PACH'
  L[1]  = LAYOUT_VERSION;
  L[2]  = MAX_BALLS;  L[3] = MAX_PEGS;  L[4] = MAX_SEGS;  L[5] = GRID_W;  L[6] = GRID_H;
  L[7]  = MAX_EVENTS; L[8] = EVENT_STRIDE; L[9] = MAX_BUCKETS;
  L[10] = (uint32_t)(uintptr_t)bX;      L[11] = (uint32_t)(uintptr_t)bY;
  L[12] = (uint32_t)(uintptr_t)bVX;     L[13] = (uint32_t)(uintptr_t)bVY;
  L[14] = (uint32_t)(uintptr_t)bR;      L[15] = (uint32_t)(uintptr_t)bVal;
  L[16] = (uint32_t)(uintptr_t)bTier;   L[17] = (uint32_t)(uintptr_t)ballMat;
  L[18] = (uint32_t)(uintptr_t)ballCol; L[19] = (uint32_t)(uintptr_t)pegCol;
  L[20] = (uint32_t)(uintptr_t)pGlow;   L[21] = (uint32_t)(uintptr_t)sAng;
  L[22] = (uint32_t)(uintptr_t)sGlow;   L[23] = (uint32_t)(uintptr_t)gridOcc;
  L[24] = (uint32_t)(uintptr_t)events;  L[25] = (uint32_t)(uintptr_t)cfg;
  L[26] = (uint32_t)(uintptr_t)stats;   L[27] = (uint32_t)(uintptr_t)bucketCnt;
  L[28] = (uint32_t)(uintptr_t)bucketSum; L[29] = (uint32_t)(uintptr_t)cellCount;
  L[30] = (uint32_t)(uintptr_t)gridInfo;  L[31] = CFG_SIZE;
  L[32] = STATS_SIZE;
  L[33] = (uint32_t)(uintptr_t)sAX; L[34] = (uint32_t)(uintptr_t)sAY;
  L[35] = (uint32_t)(uintptr_t)sBX; L[36] = (uint32_t)(uintptr_t)sBY;
  gridInfo[0] = GRID_X0; gridInfo[1] = GRID_Y0; gridInfo[2] = CELL; gridInfo[3] = STATIC_MARGIN;
  return L;
}

PS_API void ps_init(uint32_t seed) {
  rngState = seed ? seed : 0x9E3779B9u;
  nBalls = nPegs = nSegs = nWells = nBuckets = nEvents = nGates = 0;
  simTime = 0.f;
  for (int i = 0; i < STATS_SIZE; ++i) stats[i] = 0.f;
  setDefaults();
  ps_layout();
}

PS_API void ps_reset_board() {
  nPegs = nSegs = nWells = nBuckets = nGates = 0;
  for (int c = 0; c <= GRID_CELLS; ++c) colStart[c] = 0;
}

PS_API int ps_add_peg(float x, float y, float r, int type, float cr, float cg, float cb) {
  if (nPegs >= MAX_PEGS) return -1;
  int i = nPegs++;
  pX[i] = x; pY[i] = y; pR[i] = r; pType[i] = (uint8_t)type; pGlow[i] = 0.f;
  pBaseR[i] = cr; pBaseG[i] = cg; pBaseB[i] = cb;
  return i;
}

static int addSegCommon(float rad, float e, int kind) {
  if (nSegs >= MAX_SEGS) return -1;
  int i = nSegs++;
  sRad[i] = rad; sE[i] = e; sKind[i] = (uint8_t)kind; sOmega[i] = 0.f; sAng[i] = 0.f;
  sBase[i] = sAmp[i] = sFreq[i] = sPhase[i] = 0.f; sMult[i] = 1.f; sGlow[i] = 0.f; sGate[i] = 0;
  return i;
}

static void segEndpoints(int i) {
  float c = fcos(sAng[i]), s = fsin(sAng[i]), h = sHalf[i];
  sAX[i] = sCX[i] - c * h; sAY[i] = sCY[i] - s * h;
  sBX[i] = sCX[i] + c * h; sBY[i] = sCY[i] + s * h;
}

PS_API int ps_add_seg(float ax, float ay, float bx, float by, float rad, float e) {
  int i = addSegCommon(rad, e, SEG_STATIC);
  if (i < 0) return -1;
  sAX[i] = ax; sAY[i] = ay; sBX[i] = bx; sBY[i] = by;
  sCX[i] = (ax + bx) * 0.5f; sCY[i] = (ay + by) * 0.5f;
  float dx = bx - ax, dy = by - ay; sHalf[i] = 0.5f * fsqrt(dx * dx + dy * dy);
  return i;
}

// Spinning gate. mult > 1 turns it into a multiplier gate (once per ball).
PS_API int ps_add_rotor(float cx, float cy, float half, float rad, float angle, float omega, float mult, float e) {
  int i = addSegCommon(rad, e, SEG_ROTOR);
  if (i < 0) return -1;
  sCX[i] = cx; sCY[i] = cy; sHalf[i] = half; sAng[i] = angle; sOmega[i] = omega; sMult[i] = mult;
  if (mult > 1.f && nGates < 8) sGate[i] = (uint8_t)(1u << nGates++);
  segEndpoints(i);
  return i;
}

// Oscillating paddle (flipper-style kinematics): angle = base + amp*sin(freq*t + phase).
PS_API int ps_add_paddle(float cx, float cy, float half, float rad, float base, float amp, float freq, float phase, float e) {
  int i = addSegCommon(rad, e, SEG_PADDLE);
  if (i < 0) return -1;
  sCX[i] = cx; sCY[i] = cy; sHalf[i] = half; sBase[i] = base; sAmp[i] = amp; sFreq[i] = freq; sPhase[i] = phase;
  sAng[i] = base + amp * fsin(phase);
  segEndpoints(i);
  return i;
}

PS_API int ps_add_well(float x, float y, float strength, float influence, float horizon) {
  if (nWells >= MAX_WELLS) return -1;
  int i = nWells++;
  wX[i] = x; wY[i] = y; wStr[i] = strength; wInf[i] = influence; wHor[i] = horizon;
  return i;
}

// edges: n+1 ascending x positions. Pass them one at a time to keep the ABI flat.
PS_API void ps_set_bucket_count(int n) { nBuckets = iclamp(n, 0, MAX_BUCKETS); }
PS_API void ps_set_bucket_edge(int i, float x) { if (i >= 0 && i <= MAX_BUCKETS) bucketEdge[i] = x; }

PS_API void ps_set_tier(int t, float radius, float invMass, float value, float r, float g, float b, int flags) {
  if (t < 0 || t >= MAX_TIERS) return;
  tR[t] = fclamp(radius, 0.05f, STATIC_MARGIN); tInvM[t] = invMass; tVal[t] = value;
  tCR[t] = r; tCG[t] = g; tCB[t] = b; tFlags[t] = (uint8_t)flags;
}

PS_API void ps_seed(uint32_t s) { rngState = s ? s : 1u; }

// Bin every static/kinematic collider into the grid. Two passes: count, then fill.
static void binRange(int ref, float x0, float y0, float x1, float y1, int fill, uint32_t* cursor) {
  int cx0 = cellX(x0 - STATIC_MARGIN), cx1 = cellX(x1 + STATIC_MARGIN);
  int cy0 = cellY(y0 - STATIC_MARGIN), cy1 = cellY(y1 + STATIC_MARGIN);
  for (int cy = cy0; cy <= cy1; ++cy)
    for (int cx = cx0; cx <= cx1; ++cx) {
      int c = cy * GRID_W + cx;
      if (!fill) { colStart[c + 1]++; continue; }
      uint32_t slot = cursor[c]++;
      if (slot < MAX_COL_REFS) colItems[slot] = (uint16_t)ref;
    }
}

static void binAll(int fill, uint32_t* cursor) {
  for (int i = 0; i < nPegs; ++i)
    binRange(i, pX[i] - pR[i], pY[i] - pR[i], pX[i] + pR[i], pY[i] + pR[i], fill, cursor);
  for (int i = 0; i < nSegs; ++i) {
    if (sKind[i] == SEG_STATIC) {
      float x0 = fminf_(sAX[i], sBX[i]) - sRad[i], x1 = fmaxf_(sAX[i], sBX[i]) + sRad[i];
      float y0 = fminf_(sAY[i], sBY[i]) - sRad[i], y1 = fmaxf_(sAY[i], sBY[i]) + sRad[i];
      binRange(SEG_REF + i, x0, y0, x1, y1, fill, cursor);
    } else {                                // kinematic: bin the whole sweep disc
      float e = sHalf[i] + sRad[i];
      binRange(SEG_REF + i, sCX[i] - e, sCY[i] - e, sCX[i] + e, sCY[i] + e, fill, cursor);
    }
  }
}

PS_API int ps_build_static_grid() {
  for (int c = 0; c <= GRID_CELLS; ++c) colStart[c] = 0;
  binAll(0, nullptr);
  for (int c = 0; c < GRID_CELLS; ++c) colStart[c + 1] += colStart[c];   // prefix sum
  static uint32_t cursor[GRID_CELLS];
  for (int c = 0; c < GRID_CELLS; ++c) cursor[c] = colStart[c];
  binAll(1, cursor);
  uint32_t total = colStart[GRID_CELLS];
  stats[ST_COL_REFS] = (float)total;
  if (total > MAX_COL_REFS) {             // clamp so lookups never read past colItems
    for (int c = 0; c <= GRID_CELLS; ++c) if (colStart[c] > MAX_COL_REFS) colStart[c] = MAX_COL_REFS;
  }
  return (int)total;
}

// ----------------------------------------------------------------------------
//  Ball lifecycle
// ----------------------------------------------------------------------------
PS_API int ps_spawn(float x, float y, float vx, float vy, int tier, float valueMul) {
  if (nBalls >= MAX_BALLS) return -1;
  tier = iclamp(tier, 0, MAX_TIERS - 1);
  int i = nBalls++;
  bX[i] = x; bY[i] = y; bVX[i] = vx; bVY[i] = vy;
  bR[i] = tR[tier]; bInvM[i] = tInvM[tier]; bVal[i] = tVal[tier] * valueMul;
  bGlow[i] = 1.f; bAge[i] = 0.f; bTier[i] = (uint8_t)tier; bFlags[i] = 0; bGates[i] = 0;
  stats[ST_SPAWNED] += 1.f;
  return i;
}

static inline void copyBall(int dst, int src) {
  bX[dst] = bX[src]; bY[dst] = bY[src]; bVX[dst] = bVX[src]; bVY[dst] = bVY[src];
  bR[dst] = bR[src]; bInvM[dst] = bInvM[src]; bVal[dst] = bVal[src]; bGlow[dst] = bGlow[src];
  bAge[dst] = bAge[src]; bTier[dst] = bTier[src]; bFlags[dst] = bFlags[src]; bGates[dst] = bGates[src];
}

static inline void killBall(int i) {        // swap-remove keeps [0, nBalls) dense
  int last = --nBalls;
  if (i != last) copyBall(i, last);
  stats[ST_KILLED] += 1.f;
}

PS_API void ps_clear_balls() { nBalls = 0; }
PS_API int  ps_ball_count() { return nBalls; }
PS_API int  ps_peg_count() { return nPegs; }
PS_API int  ps_seg_count() { return nSegs; }

// ----------------------------------------------------------------------------
//  Simulation
// ----------------------------------------------------------------------------
static void updateKinematics(float h) {
  for (int i = 0; i < nSegs; ++i) {
    if (sKind[i] == SEG_ROTOR) {
      sAng[i] += sOmega[i] * h;
      if (sAng[i] > 6.28318530718f) sAng[i] -= 6.28318530718f;
      if (sAng[i] < -6.28318530718f) sAng[i] += 6.28318530718f;
      segEndpoints(i);
    } else if (sKind[i] == SEG_PADDLE) {
      float ph = sFreq[i] * simTime + sPhase[i];
      sAng[i] = sBase[i] + sAmp[i] * fsin(ph);
      sOmega[i] = sAmp[i] * sFreq[i] * fcos(ph);
      segEndpoints(i);
    }
  }
}

static void warpBall(int i) {
  float fx = bX[i], fy = bY[i];
  float x0 = cfg[CFG_DROP_X0], x1 = cfg[CFG_DROP_X1];
  bX[i] = x0 + (x1 - x0) * frand();
  bY[i] = cfg[CFG_DROP_Y];
  bVX[i] = (frand() - 0.5f) * 3.f; bVY[i] = 0.f;
  bVal[i] *= cfg[CFG_WELL_MULT];
  bFlags[i] |= BF_WARPED; bGlow[i] = 1.f;
  emit(EV_WARP, fx, fy, bX[i], bY[i], bVal[i]);
}

static void integrate(float h) {
  const float gx = cfg[CFG_GX], gy = cfg[CFG_GY];
  const float damp = fmaxf_(0.f, 1.f - cfg[CFG_DRAG] * h);
  const float vmax = cfg[CFG_MAX_SPEED], vmax2 = vmax * vmax;
  for (int i = 0; i < nBalls; ++i) {
    float vx = bVX[i] + gx * h, vy = bVY[i] + gy * h;
    if (!(bFlags[i] & BF_WARPED)) {
      for (int w = 0; w < nWells; ++w) {
        float dx = wX[w] - bX[i], dy = wY[w] - bY[i], d2 = dx * dx + dy * dy;
        float inf = wInf[w];
        if (d2 >= inf * inf) continue;
        float d = fsqrt(d2) + 1e-4f;
        if (d < wHor[w]) { warpBall(i); vx = bVX[i]; vy = bVY[i]; break; }
        float a = wStr[w] / (d2 + 0.3f) * (1.f - d / inf);
        // radial pull + a tangential swirl so balls orbit before falling in
        vx += (dx / d * a - dy / d * a * 0.6f) * h;
        vy += (dy / d * a + dx / d * a * 0.6f) * h;
      }
    }
    vx *= damp; vy *= damp;
    float s2 = vx * vx + vy * vy;
    if (s2 > vmax2) { float k = vmax / fsqrt(s2); vx *= k; vy *= k; }
    bVX[i] = vx; bVY[i] = vy;
    bX[i] += vx * h; bY[i] += vy * h;
    bAge[i] += h;
  }
}

static void buildBallGrid() {
  for (int c = 0; c < GRID_CELLS; ++c) cellCount[c] = 0;
  for (int i = 0; i < nBalls; ++i) {
    int c = cellY(bY[i]) * GRID_W + cellX(bX[i]);
    bCell[i] = (uint16_t)c;
    cellCount[c]++;
  }
  uint32_t run = 0;
  for (int c = 0; c < GRID_CELLS; ++c) { cellStart[c] = run; run += cellCount[c]; }
  cellStart[GRID_CELLS] = run;
  // scatter (reuse cellStart as moving cursor, then restore)
  for (int i = 0; i < nBalls; ++i) sortedIdx[cellStart[bCell[i]]++] = (uint16_t)i;
  for (int c = 0; c < GRID_CELLS; ++c) cellStart[c] -= cellCount[c];
}

static inline void resolvePair(int i, int j, float e) {
  float dx = bX[j] - bX[i], dy = bY[j] - bY[i];
  float rr = bR[i] + bR[j], d2 = dx * dx + dy * dy;
  if (d2 >= rr * rr) return;
  float d, nx, ny;
  if (d2 < 1e-10f) { float a = frand() * 6.2831853f; nx = fcos(a); ny = fsin(a); d = 0.f; }
  else { d = fsqrt(d2); nx = dx / d; ny = dy / d; }
  float wi = bInvM[i], wj = bInvM[j], ws = wi + wj;
  if (ws <= 0.f) return;
  float pen = (rr - d) / ws;
  bX[i] -= nx * pen * wi; bY[i] -= ny * pen * wi;
  bX[j] += nx * pen * wj; bY[j] += ny * pen * wj;
  float rvn = (bVX[j] - bVX[i]) * nx + (bVY[j] - bVY[i]) * ny;
  if (rvn < 0.f) {
    float J = -(1.f + e) * rvn / ws;
    bVX[i] -= nx * J * wi; bVY[i] -= ny * J * wi;
    bVX[j] += nx * J * wj; bVY[j] += ny * J * wj;
  }
  stats[ST_BALL_CONTACTS] += 1.f;
}

static void collideBalls() {
  const float e = cfg[CFG_BALL_E];
  // half stencil: own cell (j after i) + E, NW, N, NE
  static const int OX[4] = { 1, -1, 0, 1 };
  static const int OY[4] = { 0,  1, 1, 1 };
  for (int cy = 0; cy < GRID_H; ++cy)
    for (int cx = 0; cx < GRID_W; ++cx) {
      int c = cy * GRID_W + cx;
      uint32_t s0 = cellStart[c], n0 = cellCount[c];
      if (!n0) continue;
      for (uint32_t a = 0; a < n0; ++a) {
        int i = sortedIdx[s0 + a];
        for (uint32_t b = a + 1; b < n0; ++b) resolvePair(i, sortedIdx[s0 + b], e);
        for (int k = 0; k < 4; ++k) {
          int nx = cx + OX[k], ny = cy + OY[k];
          if (nx < 0 || nx >= GRID_W || ny >= GRID_H) continue;
          int nc = ny * GRID_W + nx;
          uint32_t s1 = cellStart[nc], n1 = cellCount[nc];
          for (uint32_t b = 0; b < n1; ++b) resolvePair(i, sortedIdx[s1 + b], e);
        }
      }
    }
}

// Peg Overcharge: AoE shockwave on the balls around peg p + chain lightning to nearby pegs.
static void overcharge(int p, int ball) {
  if (shocksThisStep >= MAX_SHOCKS_PER_STEP) return;
  ++shocksThisStep;
  stats[ST_SHOCKS] += 1.f;
  const float R = cfg[CFG_OC_RADIUS], F = cfg[CFG_OC_FORCE];
  const float px = pX[p], py = pY[p];
  emit(EV_SHOCK, px, py, R, 0.f, 0.f);
  int cx0 = cellX(px - R), cx1 = cellX(px + R), cy0 = cellY(py - R), cy1 = cellY(py + R);
  for (int cy = cy0; cy <= cy1; ++cy)
    for (int cx = cx0; cx <= cx1; ++cx) {
      int c = cy * GRID_W + cx;
      uint32_t s = cellStart[c], n = cellCount[c];
      for (uint32_t k = 0; k < n; ++k) {
        int j = sortedIdx[s + k];
        if (j >= nBalls) continue;            // grid may be stale after a kill/split
        float dx = bX[j] - px, dy = bY[j] - py, d2 = dx * dx + dy * dy;
        if (d2 >= R * R || d2 < 1e-8f) continue;
        float d = fsqrt(d2), f = F * (1.f - d / R) * bInvM[j];
        bVX[j] += dx / d * f; bVY[j] += dy / d * f;
        bGlow[j] = 1.f;
      }
    }
  // chain lightning: hop to the nearest unvisited normal peg, up to CHAIN_N times
  int visited[MAX_CHAIN + 1]; int nv = 0; visited[nv++] = p;
  int hops = iclamp((int)cfg[CFG_CHAIN_N], 0, MAX_CHAIN);
  const float cr2 = cfg[CFG_CHAIN_R] * cfg[CFG_CHAIN_R];
  const float value = bVal[ball] * cfg[CFG_CHAIN_VALUE];
  int cur = p;
  for (int h = 0; h < hops; ++h) {
    int best = -1; float bestD = cr2;
    for (int q = 0; q < nPegs; ++q) {
      if (pType[q] != PEG_NORMAL) continue;
      bool seen = false;
      for (int v = 0; v < nv; ++v) if (visited[v] == q) { seen = true; break; }
      if (seen) continue;
      float dx = pX[q] - pX[cur], dy = pY[q] - pY[cur], d2 = dx * dx + dy * dy;
      if (d2 < bestD) { bestD = d2; best = q; }
    }
    if (best < 0) break;
    pGlow[best] = 1.f;
    stats[ST_PEG_VALUE] += value;
    emit(EV_ARC, pX[cur], pY[cur], pX[best], pY[best], value);
    visited[nv++] = best; cur = best;
  }
}

static void splitBall(int i) {
  if (nBalls >= MAX_BALLS) return;
  bFlags[i] |= BF_SPLIT;
  int j = nBalls++;
  copyBall(j, i);
  bVX[j] = -bVX[i] + (frand() - 0.5f) * 2.f;
  bX[j] += (bVX[j] >= 0.f ? 1.f : -1.f) * bR[i] * 0.5f;
  stats[ST_SPAWNED] += 1.f;
  emit(EV_SPLIT, bX[i], bY[i], (float)bTier[i], bVal[i], 0.f);
}

static void collideStatic() {
  const float pegE = cfg[CFG_PEG_E], kick = cfg[CFG_BUMPER_KICK];
  const float fr = 1.f - cfg[CFG_FRICTION], hitSpeed = cfg[CFG_HIT_SPEED];
  const float bumperValue = cfg[CFG_BUMPER_VALUE], ocChance = cfg[CFG_OC_CHANCE];
  const float wallX = cfg[CFG_WALL_X];
  for (int i = 0; i < nBalls; ++i) {
    float x = bX[i], y = bY[i], vx = bVX[i], vy = bVY[i], r = bR[i];
    int c = cellY(y) * GRID_W + cellX(x);
    uint32_t s = colStart[c], e = colStart[c + 1];
    for (uint32_t k = s; k < e; ++k) {
      int ref = colItems[k];
      if (ref < SEG_REF) {
        // ---- circle vs circle (peg / bumper) ----
        float dx = x - pX[ref], dy = y - pY[ref], rr = r + pR[ref], d2 = dx * dx + dy * dy;
        if (d2 >= rr * rr || d2 < 1e-12f) continue;
        float d = fsqrt(d2), nx = dx / d, ny = dy / d;
        x += nx * (rr - d); y += ny * (rr - d);
        float vn = vx * nx + vy * ny;
        stats[ST_STATIC_CONTACTS] += 1.f;
        if (vn >= 0.f) continue;
        bool bumper = pType[ref] == PEG_BUMPER;
        float tx = vx - vn * nx, ty = vy - vn * ny, el = bumper ? 0.9f : pegE;
        vx = tx * fr - el * vn * nx; vy = ty * fr - el * vn * ny;
        if (bumper) { vx += nx * kick; vy += ny * kick; }
        else {                                // tangential jitter: no ball balances on a peg forever
          float j = (frand() - 0.5f) * 0.25f;
          vx += -ny * j; vy += nx * j;
        }
        if (-vn > hitSpeed || bumper) {
          pGlow[ref] = 1.f;
          bGlow[i] = fminf_(1.f, bGlow[i] + 0.5f);
          float v = bVal[i] * (bumper ? bumperValue : 1.f);
          stats[ST_PEG_VALUE] += v;
          emit(bumper ? EV_BUMPER : EV_PEG, pX[ref], pY[ref], (float)ref, v, -vn);
          if (bumper) {
            if ((tFlags[bTier[i]] & TF_SPLIT) && !(bFlags[i] & BF_SPLIT)) {
              bX[i] = x; bY[i] = y; bVX[i] = vx; bVY[i] = vy;
              splitBall(i);
            }
          } else if (ocChance > 0.f && frand() < ocChance) {
            bX[i] = x; bY[i] = y; bVX[i] = vx; bVY[i] = vy;
            overcharge(ref, i);
            vx = bVX[i]; vy = bVY[i];
          }
        }
      } else {
        // ---- circle vs capsule (wall / rotor / paddle) ----
        int sg = ref - SEG_REF;
        float ax = sAX[sg], ay = sAY[sg], abx = sBX[sg] - ax, aby = sBY[sg] - ay;
        float len2 = abx * abx + aby * aby;
        float t = len2 > 1e-12f ? fclamp(((x - ax) * abx + (y - ay) * aby) / len2, 0.f, 1.f) : 0.f;
        float qx = ax + abx * t, qy = ay + aby * t;
        float dx = x - qx, dy = y - qy, rr = r + sRad[sg], d2 = dx * dx + dy * dy;
        if (d2 >= rr * rr) continue;
        float d = fsqrt(d2), nx, ny;
        if (d < 1e-6f) { float l = fsqrt(len2) + 1e-9f; nx = -aby / l; ny = abx / l; }
        else { nx = dx / d; ny = dy / d; }
        x += nx * (rr - d); y += ny * (rr - d);
        // surface velocity of the kinematic body at the contact point: omega x (q - c)
        float w = sKind[sg] == SEG_STATIC ? 0.f : sOmega[sg];
        float svx = -w * (qy - sCY[sg]), svy = w * (qx - sCX[sg]);
        float rvx = vx - svx, rvy = vy - svy, vn = rvx * nx + rvy * ny;
        stats[ST_STATIC_CONTACTS] += 1.f;
        if (vn < 0.f) {
          float tx = rvx - vn * nx, ty = rvy - vn * ny, el = sE[sg];
          vx = svx + tx * fr - el * vn * nx;
          vy = svy + ty * fr - el * vn * ny;
          sGlow[sg] = fminf_(1.f, sGlow[sg] + 0.35f);
        }
        uint8_t gbit = sGate[sg];
        if (gbit && !(bGates[i] & gbit)) {
          bGates[i] |= gbit;
          bVal[i] *= sMult[sg];
          bGlow[i] = 1.f; sGlow[sg] = 1.f;
          emit(EV_GATE, qx, qy, (float)sg, bVal[i], sMult[sg]);
        }
      }
    }
    // hard side walls as a safety net (tunnelling at hyper-speed)
    if (x < -wallX + r) { x = -wallX + r; if (vx < 0.f) vx = -vx * pegE; }
    if (x >  wallX - r) { x =  wallX - r; if (vx > 0.f) vx = -vx * pegE; }
    bX[i] = x; bY[i] = y; bVX[i] = vx; bVY[i] = vy;
  }
}

static void scoreAndCull() {
  const float bucketY = cfg[CFG_BUCKET_Y], killY = cfg[CFG_KILL_Y], maxAge = cfg[CFG_MAX_AGE];
  for (int i = nBalls - 1; i >= 0; --i) {
    float x = bX[i], y = bY[i];
    if (x != x || y != y) { killBall(i); continue; }                       // NaN guard
    if (y < bucketY && nBuckets > 0 && x >= bucketEdge[0] && x <= bucketEdge[nBuckets]) {
      int k = 0;
      while (k < nBuckets - 1 && x > bucketEdge[k + 1]) ++k;
      bucketCnt[k] += 1.f; bucketSum[k] += bVal[i];
      emit(EV_BUCKET, x, y, (float)k, bVal[i], (float)bTier[i]);
      killBall(i);
      continue;
    }
    if (y < killY || y > 30.f || x < -14.f || x > 14.f || bAge[i] > maxAge) killBall(i);
  }
}

static void writeRender(float frameDt) {
  const float z = cfg[CFG_BALL_Z];
  const float decay = fmaxf_(0.f, 1.f - cfg[CFG_GLOW_DECAY] * frameDt);
  for (int i = 0; i < nBalls; ++i) {
    float* m = &ballMat[i * 16];
    float s = bR[i];
    m[0] = s;   m[1] = 0.f; m[2] = 0.f;  m[3] = 0.f;
    m[4] = 0.f; m[5] = s;   m[6] = 0.f;  m[7] = 0.f;
    m[8] = 0.f; m[9] = 0.f; m[10] = s;   m[11] = 0.f;
    m[12] = bX[i]; m[13] = bY[i]; m[14] = z; m[15] = 1.f;
    bGlow[i] *= decay;
    int t = bTier[i];
    float g = 1.f + bGlow[i] * 2.5f;
    float* col = &ballCol[i * 3];
    col[0] = tCR[t] * g; col[1] = tCG[t] * g; col[2] = tCB[t] * g;
  }
  for (int p = 0; p < nPegs; ++p) {
    pGlow[p] *= decay;
    float g = 0.3f + pGlow[p] * 4.f;
    float* col = &pegCol[p * 3];
    col[0] = pBaseR[p] * g; col[1] = pBaseG[p] * g; col[2] = pBaseB[p] * g;
  }
  for (int sg = 0; sg < nSegs; ++sg) sGlow[sg] *= decay;
}

static void gridTelemetry() {
  int occ = 0; uint32_t mx = 0;
  for (int c = 0; c < GRID_CELLS; ++c) {
    uint32_t n = cellCount[c];
    gridOcc[c] = (uint8_t)(n > 255u ? 255u : n);
    if (n) { ++occ; if (n > mx) mx = n; }
  }
  stats[ST_OCC_CELLS] = (float)occ; stats[ST_OCC_MAX] = (float)mx;
}

// Advance `substeps` fixed steps of length h. Per-call accumulators are reset
// on entry, so after the call JS reads: stats, events[0..ret), bucketCnt/Sum.
PS_API int ps_step(float h, int substeps) {
  nEvents = 0; shocksThisStep = 0;
  stats[ST_BALL_CONTACTS] = stats[ST_STATIC_CONTACTS] = stats[ST_PEG_VALUE] = 0.f;
  stats[ST_EVENTS_DROPPED] = stats[ST_SHOCKS] = stats[ST_SPAWNED] = stats[ST_KILLED] = 0.f;
  for (int k = 0; k < MAX_BUCKETS; ++k) { bucketCnt[k] = 0.f; bucketSum[k] = 0.f; }
  for (int s = 0; s < substeps; ++s) {
    simTime += h;
    updateKinematics(h);
    integrate(h);
    buildBallGrid();
    collideBalls();
    collideStatic();
    scoreAndCull();
  }
  if (substeps == 0) buildBallGrid();
  gridTelemetry();
  writeRender(h * (float)substeps);
  stats[ST_BALLS] = (float)nBalls;
  stats[ST_EVENTS] = (float)nEvents;
  stats[ST_SIM_TIME] = simTime;
  stats[ST_SUBSTEPS] = (float)substeps;
  return nEvents;
}
