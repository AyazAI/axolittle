// Axolittle engine: a neural cellular automaton with hand-written backprop.
// Compiles to a few KB of WebAssembly. No libc, no allocator, no dependencies.
//
// Every cell holds C numbers (RGBA + hidden). Each step a cell looks at its 3x3
// neighbourhood, runs one tiny shared network, and nudges its own numbers.

#define N 32              // grid side
#define G (N + 2)         // grid side with a one-cell dead border
#define C 12              // channels per cell
#define P (4 * C)         // perception: self, two slopes, and difference from the neighbours
#define H 64              // hidden units
#define NP (P * H + H + H * C)
#define TMAX 64           // longest unroll
#define POOL 6            // organisms kept alive between training steps
#define BMAX 8

typedef float v4 __attribute__((vector_size(16)));
typedef unsigned u32;
#define EXPORT(name) __attribute__((export_name(#name))) name
#define AT(y, x) (((y) * G + (x)) * C)

typedef struct { v4 w1[P][H / 4]; v4 b[H / 4]; v4 w2[H][C / 4]; } Net;

static Net net, grad;
static v4 target_v[N * N];
static float care[N * N];                             // how much each cell's error counts
static v4 live_v[G * G * C / 4];                      // the organism on screen
static v4 pool[POOL][G * G * C / 4];
static float pool_loss[POOL];
static v4 hist[TMAX + 1][G * G * C / 4];              // states during one unroll
static v4 tape[TMAX * N * N][(P + H) / 4];            // activations of cells that fired
static unsigned short fired[TMAX * N * N];
static int tape_at[TMAX + 1];
static unsigned char life[TMAX][G * G];
static v4 g_a[G * G * C / 4], g_b[G * G * C / 4];

static int seed_x = N / 2, seed_y = N / 2;            // where life starts
void EXPORT(set_seed)(int x, int y) { seed_x = x; seed_y = y; }

static u32 rng = 2463534242u;
static u32 rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float rndf(void) { return (float)(rnd() >> 8) * (1.0f / 16777216.0f); }

float *EXPORT(net_ptr)(void) { return (float *)&net; }
float *EXPORT(grad_ptr)(void) { return (float *)&grad; }
float *EXPORT(target_ptr)(void) { return (float *)target_v; }
float *EXPORT(live_ptr)(void) { return (float *)live_v; }
int EXPORT(n_params)(void) { return NP; }
void EXPORT(seed_rng)(u32 s) { rng = s ? s : 1; }

static void zero(void *p, int bytes) { v4 *v = p; for (int i = 0; i < bytes / 16; i++) v[i] = (v4){0}; }
static void copy(void *d, const void *s, int bytes) { v4 *a = d; const v4 *b = s; for (int i = 0; i < bytes / 16; i++) a[i] = b[i]; }

static void plant(float *s) {
  zero(s, sizeof live_v);
  float *c = s + AT(seed_y + 1, seed_x + 1);
  for (int k = 3; k < C; k++) c[k] = 1.0f;
}

// A cell is alive if it or any neighbour is opaque enough.
// Used only while pre-training the stem cell: rewards hidden channels that work out
// where in the body a cell is, which every later creature can build on.
static float aux = 0;
void EXPORT(set_compass)(float a) { aux = a; }
static void compass(const float *s, float *g, float scale) {
  const float *tg = (const float *)target_v;
  for (int y = 0; y < N; y++)
    for (int x = 0; x < N; x++) {
      if (tg[(y * N + x) * 4 + 3] < 0.1f) continue;
      float u = (x - seed_x) / 12.0f, v = (y - seed_y) / 12.0f;
      float u2 = u * u, v2 = v * v;
      float want[6] = {u, v, 2.5f * u * (1 - .6f * u2), 2.5f * v * (1 - .6f * v2), 1 - 2.2f * u2 + .7f * u2 * u2, 1 - 2.2f * v2 + .7f * v2 * v2};
      for (int k = 0; k < 6; k++)
        g[AT(y + 1, x + 1) + 4 + k] += 2 * (s[AT(y + 1, x + 1) + 4 + k] - want[k]) * scale * aux / (N * N * 4);
    }
}
static int alive(const float *s, int y, int x) {
  for (int j = y - 1; j <= y + 1; j++)
    for (int i = x - 1; i <= x + 1; i++)
      if (s[AT(j, i) + 3] > 0.1f) return 1;
  return 0;
}

static void perceive(const float *s, int y, int x, v4 *p) {
  const v4 *a = (const v4 *)(s + AT(y - 1, x - 1)), *b = (const v4 *)(s + AT(y, x - 1)), *c = (const v4 *)(s + AT(y + 1, x - 1));
  const int q = C / 4;
  for (int k = 0; k < q; k++) {
    v4 d1 = a[k + 2 * q] - a[k], d2 = b[k + 2 * q] - b[k], d3 = c[k + 2 * q] - c[k];
    p[k] = b[k + q];
    p[k + q] = (d1 + d2 + d2 + d3) * 0.125f;
    p[k + 2 * q] = ((c[k] - a[k]) + 2.0f * (c[k + q] - a[k + q]) + (c[k + 2 * q] - a[k + 2 * q])) * 0.125f;
    p[k + 3 * q] = (a[k] + a[k + 2 * q] + c[k] + c[k + 2 * q] + 2.0f * (a[k + q] + b[k] + b[k + 2 * q] + c[k + q]) - 12.0f * b[k + q]) * 0.125f;
  }
}

static void think(const v4 *p, v4 *h, v4 *o) {
  const float *pf = (const float *)p;
  for (int blk = 0; blk < H / 4; blk += 4) {
    v4 a = net.b[blk], b = net.b[blk + 1], c = net.b[blk + 2], d = net.b[blk + 3];
    for (int i = 0; i < P; i++) {
      v4 s = {pf[i], pf[i], pf[i], pf[i]};
      const v4 *w = &net.w1[i][blk];
      a += s * w[0]; b += s * w[1]; c += s * w[2]; d += s * w[3];
    }
    h[blk] = a; h[blk + 1] = b; h[blk + 2] = c; h[blk + 3] = d;
  }
  float *hf = (float *)h;
  v4 a = {0}, b = {0}, c = {0};
  for (int j = 0; j < H; j++) {
    if (hf[j] <= 0) { hf[j] = 0; continue; }
    v4 s = {hf[j], hf[j], hf[j], hf[j]};
    a += s * net.w2[j][0]; b += s * net.w2[j][1]; c += s * net.w2[j][2];
  }
  o[0] = a; o[1] = b; o[2] = c;
}

// One step from s to d. With t >= 0 it also records what backprop needs.
static void step(const float *s, float *d, int t, float rate) {
  static unsigned char pre[G * G];
  int n = t >= 0 ? tape_at[t] : 0;
  copy(d, s, sizeof live_v);
  for (int y = 1; y <= N; y++)
    for (int x = 1; x <= N; x++) {
      int a = pre[y * G + x] = alive(s, y, x);
      if (!a || rndf() >= rate) continue;
      v4 *rec = tape[n], o[C / 4];
      perceive(s, y, x, rec);
      think(rec, rec + P / 4, o);
      v4 *c = (v4 *)(d + AT(y, x));
      for (int k = 0; k < C / 4; k++) c[k] += o[k];
      if (t >= 0) fired[n++] = y * G + x;
    }
  static unsigned char post[G * G];
  for (int y = 1; y <= N; y++)
    for (int x = 1; x <= N; x++) post[y * G + x] = pre[y * G + x] && alive(d, y, x);
  for (int y = 1; y <= N; y++)
    for (int x = 1; x <= N; x++) {
      if (!post[y * G + x]) zero(d + AT(y, x), C * 4);
      if (t >= 0) life[t][y * G + x] = post[y * G + x];
    }
  if (t >= 0) tape_at[t + 1] = n;
}

// Eyes and mouths are a handful of cells, so plain averaging ignores them.
// Count a cell's error more when its colour stands out from the area around it.
void EXPORT(focus)(float k) {
  const float *tg = (const float *)target_v;
  for (int y = 0; y < N; y++)
    for (int x = 0; x < N; x++) {
      float mean[4] = {0}, n = 0, d = 0;
      for (int j = y - 4; j <= y + 4; j++)
        for (int i = x - 4; i <= x + 4; i++) {
          if (i < 0 || j < 0 || i >= N || j >= N || tg[(j * N + i) * 4 + 3] < 0.5f) continue;
          for (int c = 0; c < 3; c++) mean[c] += tg[(j * N + i) * 4 + c];
          n++;
        }
      if (n > 0 && tg[(y * N + x) * 4 + 3] > 0.5f)
        for (int c = 0; c < 3; c++) { float e = tg[(y * N + x) * 4 + c] - mean[c] / n; d += e * e; }
      care[y * N + x] = 1 + k * d;
    }
}

// Mean squared RGBA error of s; fills g with its gradient when asked.
static float loss_of(const float *s, float *g, float scale) {
  const float *tg = (const float *)target_v;
  float sum = 0;
  if (g) zero(g, sizeof g_a);
  for (int y = 0; y < N; y++)
    for (int x = 0; x < N; x++)
      for (int k = 0; k < 4; k++) {
        float e = s[AT(y + 1, x + 1) + k] - tg[(y * N + x) * 4 + k];
        sum += e * e;
        if (g) g[AT(y + 1, x + 1) + k] = 2 * e * scale * care[y * N + x] / (N * N * 4);
      }
  return sum / (N * N * 4);
}

// Hidden values that drift far from zero make long runs unstable. Pull them back.
static void tame(const float *s, float *g, float scale) {
  for (int y = 1; y <= N; y++)
    for (int x = 1; x <= N; x++)
      for (int k = 0; k < C; k++) {
        float v = s[AT(y, x) + k];
        if (v > 2) g[AT(y, x) + k] += 2 * (v - 2) * scale / (N * N * C);
        if (v < -2) g[AT(y, x) + k] += 2 * (v + 2) * scale / (N * N * C);
      }
}

static float dot3(const v4 *a, const v4 *b) {
  v4 s = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return s[0] + s[1] + s[2] + s[3];
}

static void backward(int steps, float scale) {
  float *g = (float *)g_a, *q = (float *)g_b;
  for (int t = steps - 1; t >= 0; t--) {
    for (int y = 1; y <= N; y++)
      for (int x = 1; x <= N; x++)
        if (!life[t][y * G + x]) zero(g + AT(y, x), C * 4);
    copy(q, g, sizeof g_a);
    for (int n = tape_at[t]; n < tape_at[t + 1]; n++) {
      int at = fired[n];
      if (!life[t][at]) continue;
      const v4 *p = tape[n], *hv = p + P / 4, *go = (const v4 *)(g + at * C);
      const float *pf = (const float *)p, *h = (const float *)hv;
      v4 dhv[H / 4]; float *dh = (float *)dhv;
      for (int j = 0; j < H; j++) {
        if (h[j] <= 0) { dh[j] = 0; continue; }
        dh[j] = dot3(net.w2[j], go);
        for (int k = 0; k < C / 4; k++) grad.w2[j][k] += go[k] * h[j];
      }
      for (int j = 0; j < H / 4; j++) grad.b[j] += dhv[j];
      v4 dpv[P / 4]; float *dp = (float *)dpv;
      for (int i = 0; i < P; i++) {
        v4 s = {pf[i], pf[i], pf[i], pf[i]}, sum = {0};
        for (int j = 0; j < H / 4; j++) {
          grad.w1[i][j] += s * dhv[j];
          sum += net.w1[i][j] * dhv[j];
        }
        dp[i] = sum[0] + sum[1] + sum[2] + sum[3];
      }
      // Transpose of perceive(): hand the blame back to the neighbours.
      v4 *c = (v4 *)(q + at * C);
      const int e = C / 4, r = G * C / 4;
      for (int k = 0; k < e; k++, c++) {
        v4 sx = dpv[k + e] * 0.125f, sy = dpv[k + 2 * e] * 0.125f;
        v4 l = dpv[k + 3 * e] * 0.125f;
        c[0] += dpv[k] - 12 * l;
        c[e] += 2 * (l + sx);  c[-e] += 2 * (l - sx);
        c[r] += 2 * (l + sy);  c[-r] += 2 * (l - sy);
        c[r + e] += l + sx + sy;  c[-r - e] += l - sx - sy;
        c[-r + e] += l + sx - sy; c[r - e] += l - sx + sy;
      }
    }
    if (t && (t & 7) == 0) tame((float *)hist[t], q, scale);
    float *tmp = g; g = q; q = tmp;
  }
}

static void wound(float *s, float cx, float cy, float r) {
  for (int y = 1; y <= N; y++)
    for (int x = 1; x <= N; x++) {
      float dx = x - 1 + 0.5f - cx, dy = y - 1 + 0.5f - cy;
      if (dx * dx + dy * dy < r * r) zero(s + AT(y, x), C * 4);
    }
}

// Cut everything on one side of a random line through the body.
static void slice(float *s) {
  float a = rndf() * 2 - 1, b = rndf() * 2 - 1, o = (rndf() - 0.5f) * 8;
  for (int y = 1; y <= N; y++)
    for (int x = 1; x <= N; x++)
      if (a * (x - 1 - seed_x) + b * (y - 1 - seed_y) + o * (a * a + b * b) > 0) zero(s + AT(y, x), C * 4);
}

void EXPORT(pool_reset)(void) {
  for (int i = 0; i < POOL; i++) { plant((float *)pool[i]); pool_loss[i] = 1; }
}

// Unroll `batch` organisms, accumulate gradients, return the mean loss.
float EXPORT(train)(int batch, int steps, int injure) {
  if (batch > BMAX) batch = BMAX;
  if (steps > TMAX) steps = TMAX;
  zero(&grad, sizeof grad);
  float total = 0;
  int reborn = rnd() % 12;
  for (int b = 0; b < batch; b++) {
    int id = rnd() % POOL;
    float *s = (float *)hist[0];
    copy(s, pool[id], sizeof live_v);
    if (b == reborn || pool_loss[id] > 0.5f) plant(s);
    else if (injure && rndf() < 0.45f) {
      if (rnd() & 1) slice(s);
      else wound(s, 6 + rndf() * 20, 6 + rndf() * 20, 3 + rndf() * 6);
      if (loss_of(s, 0, 1) > 0.9f) plant(s);
    }
    tape_at[0] = 0;
    for (int t = 0; t < steps; t++) step((float *)hist[t], (float *)hist[t + 1], t, 0.5f);
    const float *end = (const float *)hist[steps];
    float l = loss_of(end, (float *)g_a, 1.0f / batch);
    tame(end, (float *)g_a, 1.0f / batch);
    if (aux > 0) compass(end, (float *)g_a, 1.0f / batch);
    total += l;
    int living = 0;
    for (int i = 0; i < N * N; i++) living += life[steps - 1][(i / N + 1) * G + i % N + 1];
    if (living == 0 || !(l < 0.5f)) { plant((float *)pool[id]); pool_loss[id] = 1; if (!(l < 1e6f)) continue; }
    else { copy(pool[id], end, sizeof live_v); pool_loss[id] = l; }
    backward(steps, 1.0f / batch);
  }
  return total / batch;
}

// ---- the organism on screen ----
void EXPORT(live_seed)(void) { plant((float *)live_v); }
void EXPORT(live_step)(int n) {
  static v4 next[G * G * C / 4];
  while (n-- > 0) { step((float *)live_v, (float *)next, -1, 0.5f); copy(live_v, next, sizeof live_v); }
}
void EXPORT(live_wound)(float x, float y, float r) { wound((float *)live_v, x, y, r); }
float EXPORT(live_loss)(void) { return loss_of((float *)live_v, 0, 1); }

// ---- test hook: loss and gradient for one fixed unroll from the live state ----
float EXPORT(check)(int steps, u32 seed) {
  zero(&grad, sizeof grad);
  seed_rng(seed);
  copy(hist[0], live_v, sizeof live_v);
  tape_at[0] = 0;
  for (int t = 0; t < steps; t++) step((float *)hist[t], (float *)hist[t + 1], t, 0.5f);
  float l = loss_of((float *)hist[steps], (float *)g_a, 1);
  backward(steps, 0);
  return l;
}
