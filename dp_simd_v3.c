/* dp_simd_v3.c - Zero-Float Coupled-Recursion Block-AXPY Integer Lower-Bound DP
 *
 * Computes a mathematically rigorous integer lower bound
 *     mant * 2^shift <= e(P)
 * on the number of linear extensions e(P) of a 2D poset P given as integer points
 * (x, y) ordered by (x, y) <_P (x', y') iff x < x' and y <= y'.
 *
 * Key properties:
 *   1. Zero floating-point types, headers, or operations anywhere in the translation unit.
 *   2. Exact integer downward floor-shift invariant: before level s, if max(prev) > floor(VAL_MAX / G_m),
 *      all entries of prev are shifted right by the minimal d >= 0 so max(prev >> d) <= floor(VAL_MAX / G_m).
 *      Because every constant-y row is a chain, each order ideal I has at most G_m lower covers J,
 *      so sum_J prev[J] <= G_m * floor(VAL_MAX / G_m) <= VAL_MAX (unsigned overflow is impossible)
 *      and by induction cur[I] * 2^{shift_s} <= e(I) pointwise.
 *   3. Exact subset-cardinality short-circuit in coupled_add: mu_J <= mu_I implies S(mu_J) subset S(mu_I),
 *      so cJ == cI forces S(mu_J) == S(mu_I) with identical lex ranks, collapsing the subtree to dst[t] += src[t].
 *   4. Meet-in-the-middle (MITM) exact 256-bit unsigned accumulation for centrally symmetric point sets
 *      (S = cx - S, cy - S), verified on distinct input points; optional 5th CLI arg disables MITM for testing.
 *   5. All runtime safety and overflow guards use unconditional REQUIRE(...) checks (never stripped by -DNDEBUG).
 *
 * Portable compilation:
 *   cc -O3 -Wall -Wextra -pthread dp_simd_v3.c -o dp_v3_32
 *   cc -O3 -Wall -Wextra -pthread -DUSE_U64 dp_simd_v3.c -o dp_v3_64
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

#define REQUIRE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FATAL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        abort(); \
    } \
} while (0)

#ifdef USE_U64
typedef uint64_t val_t;
#define VAL_MAX 0xFFFFFFFFFFFFFFFFULL
#else
typedef uint32_t val_t;
#define VAL_MAX 0xFFFFFFFFULL
#endif

#define MAX_M 160
#define MAX_U 256
#define MAX_N 512
#define MAX_L 32

typedef struct { int x, y; } Pt;

static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}
static int cmp_pt_yx(const void *a, const void *b) {
    const Pt *p = (const Pt *)a, *q = (const Pt *)b;
    if (p->y != q->y) return (p->y > q->y) - (p->y < q->y);
    return (p->x > q->x) - (p->x < q->x);
}

static int G_n, G_m, G_U, G_Smax;
static int G_len[MAX_M];
static int G_chain_x[MAX_M][MAX_L + 1]; /* G_chain_x[a][L] = G_U (+inf) */
static int G_max_rem[MAX_M + 1];
static int G_hlim[MAX_M][MAX_U + 1];

/* CNT[a][rem][mu] stored as uint32_t (checked <= 2^32 - 1 unconditionally during build) */
static uint32_t *G_cnt = NULL;
static size_t G_cnt_stride_rem; /* G_U + 1 */
static size_t G_cnt_stride_a;   /* (G_Smax + 1) * (G_U + 1) */

static inline uint32_t get_cnt(int a, int rem, int mu) {
    return G_cnt[(size_t)a * G_cnt_stride_a + (size_t)rem * G_cnt_stride_rem + (size_t)mu];
}
static inline void set_cnt(int a, int rem, int mu, uint32_t val) {
    G_cnt[(size_t)a * G_cnt_stride_a + (size_t)rem * G_cnt_stride_rem + (size_t)mu] = val;
}

static void build_cnt(int smax) {
    G_Smax = smax;
    G_cnt_stride_rem = (size_t)(G_U + 1);
    G_cnt_stride_a   = (size_t)(smax + 1) * G_cnt_stride_rem;
    size_t total = (size_t)(G_m + 1) * G_cnt_stride_a;
    G_cnt = (uint32_t *)calloc(total, sizeof(uint32_t));
    REQUIRE(G_cnt != NULL, "calloc failed for G_cnt");

    for (int a = 0; a < G_m; a++) {
        int L = G_len[a];
        for (int mu = 0; mu <= G_U; mu++) {
            int hl = 0;
            while (hl < L && G_chain_x[a][hl] <= mu) hl++;
            G_hlim[a][mu] = hl;
        }
    }

    for (int mu = 0; mu <= G_U; mu++) set_cnt(G_m, 0, mu, 1U);
    for (int a = G_m - 1; a >= 0; a--) {
        int max_r = G_max_rem[a] < smax ? G_max_rem[a] : smax;
        int max_after = G_max_rem[a + 1];
        for (int rem = 0; rem <= max_r; rem++) {
            int h_lo = rem - max_after;
            if (h_lo < 0) h_lo = 0;
            for (int mu = 0; mu <= G_U; mu++) {
                int hl = G_hlim[a][mu];
                int h_top = hl < rem ? hl : rem;
                uint64_t sum = 0;
                for (int h = h_lo; h <= h_top; h++) {
                    int xh = G_chain_x[a][h];
                    int nmu = xh < mu ? xh : mu;
                    sum += get_cnt(a + 1, rem - h, nmu);
                }
                REQUIRE(sum <= 0xFFFFFFFFULL, "G_cnt entry exceeds uint32_t");
                set_cnt(a, rem, mu, (uint32_t)sum);
            }
        }
    }
}

static void coupled_add(int b, int mu_J, int mu_I, int rem,
                        uint64_t idx_J, uint64_t idx_I,
                        const val_t * __restrict prev,
                        val_t * __restrict cur) {
    REQUIRE(mu_J <= mu_I, "coupled_add invariant mu_J <= mu_I violated");
    if (b >= G_m - 1) {
        REQUIRE(b == G_m - 1 && rem <= G_hlim[b][mu_J] && rem <= G_hlim[b][mu_I],
                "coupled_add leaf reached with invalid remainder");
        cur[idx_I] += prev[idx_J];
        return;
    }
    int max_after = G_max_rem[b + 1];
    int h_lo = rem - max_after;
    if (h_lo < 0) h_lo = 0;
    int hl_J = G_hlim[b][mu_J];
    int h_top = hl_J < rem ? hl_J : rem;

    uint64_t rJ = idx_J;
    uint64_t rI = idx_I;
    const int *cx = G_chain_x[b];
    const uint32_t *cnt_next = G_cnt + (size_t)(b + 1) * G_cnt_stride_a;
    size_t srem = G_cnt_stride_rem;

    for (int h = h_lo; h <= h_top; h++) {
        int xh = cx[h];
        int nmu_J = xh < mu_J ? xh : mu_J;
        int nmu_I = xh < mu_I ? xh : mu_I;
        int nrem = rem - h;
        const uint32_t *row = cnt_next + (size_t)nrem * srem;
        uint32_t cJ = row[nmu_J];
        uint32_t cI = row[nmu_I];
        REQUIRE(cJ <= cI, "coupled_add subset cardinality invariant cJ <= cI violated");
        if (cJ > 0) {
            if (cJ == cI) {
                if (cJ == 1) {
                    cur[rI] += prev[rJ];
                } else {
                    const val_t * __restrict src = prev + rJ;
                    val_t * __restrict dst = cur + rI;
                    for (uint32_t t = 0; t < cJ; t++) dst[t] += src[t];
                }
            } else {
                coupled_add(b + 1, nmu_J, nmu_I, nrem, rJ, rI, prev, cur);
            }
        }
        rJ += cJ;
        rI += cI;
    }
}

/* Specialized leaf for last 2 chains: a == G_m - 2 */
static inline void step_last2(int mu, int rem_I,
                              uint64_t idx_J, uint64_t idx_I,
                              const val_t * __restrict prev,
                              val_t * __restrict cur) {
    const int a = G_m - 2;
    const int b = G_m - 1;
    const int Lb = G_len[b];
    const int *cxa = G_chain_x[a];
    const int *cxb = G_chain_x[b];
    const int rem_J = rem_I - 1;

    int h_lo = rem_J - Lb;
    if (h_lo < 0) h_lo = 0;
    int hl = G_hlim[a][mu];
    int h_top = hl < rem_I ? hl : rem_I;

    uint64_t rI = idx_I;
    uint64_t rJ = idx_J;
    uint64_t prev_rJ = 0;
    int prev_okJ = 0;

    for (int h = h_lo; h <= h_top; h++) {
        int xh = cxa[h];
        int nmu = xh < mu ? xh : mu;
        int nb_I = rem_I - h;
        int okI = (nb_I >= 0 && nb_I <= Lb && (nb_I == 0 || cxb[nb_I - 1] <= nmu));
        int nb_J = rem_J - h;
        int okJ = (nb_J >= 0 && nb_J <= Lb && (nb_J == 0 || cxb[nb_J - 1] <= nmu));

        if (okI) {
            if (h > 0 && prev_okJ) {
                cur[rI] += prev[prev_rJ];
            }
            if (okJ) {
                cur[rI] += prev[rJ];
            }
        }
        prev_rJ = rJ;
        prev_okJ = okJ;
        rI += (uint64_t)okI;
        rJ += (uint64_t)okJ;
    }
}

static void step_same_prefix(int a, int mu, int rem_I,
                             uint64_t idx_J, uint64_t idx_I,
                             const val_t * __restrict prev,
                             val_t * __restrict cur) {
    if (a == G_m - 2) {
        step_last2(mu, rem_I, idx_J, idx_I, prev, cur);
        return;
    }
    if (a == G_m - 1) {
        if (rem_I >= 1 && rem_I <= G_hlim[a][mu]) cur[idx_I] += prev[idx_J];
        return;
    }
    int max_after = G_max_rem[a + 1];
    int rem_J = rem_I - 1;
    int h_lo = rem_J - max_after;
    if (h_lo < 0) h_lo = 0;

    int hl = G_hlim[a][mu];
    int h_top_I = hl < rem_I ? hl : rem_I;

    uint64_t rI = idx_I;
    uint64_t rJ = idx_J;
    uint64_t prev_rJ = 0;
    uint32_t prev_cJ = 0;

    const int *cx = G_chain_x[a];
    const uint32_t *cnt_next = G_cnt + (size_t)(a + 1) * G_cnt_stride_a;
    size_t srem = G_cnt_stride_rem;

    for (int h = h_lo; h <= h_top_I; h++) {
        int xh = cx[h];
        int nmu_I = xh < mu ? xh : mu;
        int nrem_I = rem_I - h;
        uint32_t cI = (nrem_I <= max_after) ? cnt_next[(size_t)nrem_I * srem + (size_t)nmu_I] : 0U;

        if (h > 0 && cI > 0 && prev_cJ > 0) {
            if (prev_cJ == cI) {
                if (prev_cJ == 1) {
                    cur[rI] += prev[prev_rJ];
                } else {
                    const val_t * __restrict src = prev + prev_rJ;
                    val_t * __restrict dst = cur + rI;
                    for (uint32_t t = 0; t < prev_cJ; t++) dst[t] += src[t];
                }
            } else {
                coupled_add(a + 1, cx[h - 1], nmu_I, nrem_I, prev_rJ, rI, prev, cur);
            }
        }

        uint32_t cJ = 0U;
        if (h <= rem_J && (rem_J - h) <= max_after) {
            cJ = cnt_next[(size_t)(rem_J - h) * srem + (size_t)nmu_I];
        }

        if (cI > 0 && cJ > 0) {
            step_same_prefix(a + 1, nmu_I, nrem_I, rJ, rI, prev, cur);
        }

        prev_rJ = rJ;
        prev_cJ = cJ;
        rI += cI;
        rJ += cJ;
    }
}

typedef struct {
    int h[6];
    int mu_I;
    int rem_I;
    uint64_t idx_I;
    uint64_t idx_J_same;
    uint64_t w_I;
} PrefixJob;

static PrefixJob *G_jobs = NULL;
static int G_njobs = 0;
static int G_job_cap = 0;

static void collect_jobs(int a, int depth, int mu, int rem_I, uint64_t idx_J, uint64_t idx_I, int *h_buf) {
    if (a == depth) {
        uint32_t w = get_cnt(a, rem_I, mu);
        if (w == 0) return;
        if (G_njobs == G_job_cap) {
            int new_cap = G_job_cap ? G_job_cap * 2 : 1024;
            PrefixJob *nj = (PrefixJob *)realloc(G_jobs, (size_t)new_cap * sizeof(PrefixJob));
            REQUIRE(nj != NULL, "realloc failed for G_jobs");
            G_jobs = nj;
            G_job_cap = new_cap;
        }
        PrefixJob *jb = &G_jobs[G_njobs++];
        for (int i = 0; i < depth; i++) jb->h[i] = h_buf[i];
        jb->mu_I = mu;
        jb->rem_I = rem_I;
        jb->idx_I = idx_I;
        jb->idx_J_same = idx_J;
        jb->w_I = w;
        return;
    }
    int max_after = G_max_rem[a + 1];
    int rem_J = rem_I - 1;
    int hl = G_hlim[a][mu];
    int h_top = hl < rem_I ? hl : rem_I;
    uint64_t rI = idx_I, rJ = idx_J;
    for (int h = 0; h <= h_top; h++) {
        int xh = G_chain_x[a][h];
        int nmu = xh < mu ? xh : mu;
        uint32_t cI = (rem_I - h <= max_after) ? get_cnt(a + 1, rem_I - h, nmu) : 0U;
        uint32_t cJ = (h <= rem_J && rem_J - h <= max_after) ? get_cnt(a + 1, rem_J - h, nmu) : 0U;
        if (cI > 0) {
            h_buf[a] = h;
            collect_jobs(a + 1, depth, nmu, rem_I - h, rJ, rI, h_buf);
        }
        rI += cI;
        rJ += cJ;
    }
}

typedef struct {
    int s;
    int depth;
    int start_job;
    int end_job;
    const val_t *prev;
    val_t *cur;
    val_t max_val;
} WorkerCtx;

static void *worker_run(void *arg) {
    WorkerCtx *ctx = (WorkerCtx *)arg;
    int d = ctx->depth;
    val_t mv = 0;

    for (int ji = ctx->start_job; ji < ctx->end_job; ji++) {
        const PrefixJob *jb = &G_jobs[ji];
        if (jb->rem_I > 0 && get_cnt(d, jb->rem_I - 1, jb->mu_I) > 0) {
            step_same_prefix(d, jb->mu_I, jb->rem_I, jb->idx_J_same, jb->idx_I, ctx->prev, ctx->cur);
        }
        for (int k = 0; k < d; k++) {
            if (jb->h[k] == 0) continue;
            int mu_J = G_U;
            int rem_J = ctx->s - 1;
            uint64_t rJ = 0;
            int valid = 1;
            for (int a = 0; a < d; a++) {
                int ha = jb->h[a] - (a == k ? 1 : 0);
                if (ha > rem_J || ha > G_hlim[a][mu_J]) { valid = 0; break; }
                for (int t = 0; t < ha; t++) {
                    int xt = G_chain_x[a][t];
                    int nmu = xt < mu_J ? xt : mu_J;
                    rJ += get_cnt(a + 1, rem_J - t, nmu);
                }
                int xh = G_chain_x[a][ha];
                if (xh < mu_J) mu_J = xh;
                rem_J -= ha;
            }
            if (valid) {
                uint32_t cJ = get_cnt(d, rem_J, mu_J);
                REQUIRE(cJ <= jb->w_I, "worker_run subset cardinality invariant cJ <= w_I violated");
                if (cJ > 0) {
                    if (cJ == jb->w_I) {
                        const val_t * __restrict src = ctx->prev + rJ;
                        val_t * __restrict dst = ctx->cur + jb->idx_I;
                        for (uint32_t t = 0; t < cJ; t++) dst[t] += src[t];
                    } else {
                        coupled_add(d, mu_J, jb->mu_I, jb->rem_I, rJ, jb->idx_I, ctx->prev, ctx->cur);
                    }
                }
            }
        }
        const val_t *slice = ctx->cur + jb->idx_I;
        uint64_t w = jb->w_I;
        for (uint64_t t = 0; t < w; t++) if (slice[t] > mv) mv = slice[t];
    }
    ctx->max_val = mv;
    return NULL;
}

typedef struct { unsigned __int128 lo, hi; } u256_t;

static inline void u256_add_u128(u256_t *a, unsigned __int128 b) {
    unsigned __int128 old = a->lo;
    a->lo += b;
    if (a->lo < old) a->hi += 1;
}

static void print_u256(u256_t v) {
    if (v.hi == 0 && v.lo == 0) { putchar('0'); return; }
    uint32_t chunks[12];
    int nchunks = 0;
    const unsigned __int128 BASE = 1000000000ULL;
    while (v.hi > 0 || v.lo > 0) {
        unsigned __int128 q_hi = v.hi / BASE;
        unsigned __int128 r_hi = v.hi % BASE;
        uint64_t lo_hi = (uint64_t)(v.lo >> 64);
        uint64_t lo_lo = (uint64_t)(v.lo);
        unsigned __int128 cur = (r_hi << 64) | lo_hi;
        uint64_t q1 = (uint64_t)(cur / BASE);
        unsigned __int128 r1 = cur % BASE;
        cur = (r1 << 64) | lo_lo;
        uint64_t q0 = (uint64_t)(cur / BASE);
        chunks[nchunks++] = (uint32_t)(cur % BASE);
        v.hi = q_hi;
        v.lo = ((unsigned __int128)q1 << 64) | q0;
    }
    printf("%u", chunks[nchunks - 1]);
    for (int i = nchunks - 2; i >= 0; i--) printf("%09u", chunks[i]);
}

static const val_t *G_mitm_A1 = NULL;
static const val_t *G_mitm_A2 = NULL;
static int G_mitm_s2 = 0;

static inline uint64_t rank_full(const int *h, int rem) {
    uint64_t r = 0;
    int mu = G_U;
    for (int a = 0; a < G_m; a++) {
        int ha = h[a];
        const int *cx = G_chain_x[a];
        const uint32_t *cnt_next = G_cnt + (size_t)(a + 1) * G_cnt_stride_a;
        size_t srem = G_cnt_stride_rem;
        for (int t = 0; t < ha; t++) {
            int xt = cx[t];
            int nmu = xt < mu ? xt : mu;
            r += cnt_next[(size_t)(rem - t) * srem + (size_t)nmu];
        }
        int xh = cx[ha];
        if (xh < mu) mu = xh;
        rem -= ha;
    }
    return r;
}

typedef struct {
    int depth;
    int start_job;
    int end_job;
    u256_t sum;
    int h[MAX_M];
    int hc[MAX_M];
    uint64_t idx;
} MitmCtx;

static void dfs_mitm_ctx(MitmCtx *mc, int a, int mu, int rem) {
    if (a == G_m) {
        for (int k = 0; k < G_m; k++) mc->hc[k] = G_len[k] - mc->h[G_m - 1 - k];
        uint64_t r2 = rank_full(mc->hc, G_mitm_s2);
        unsigned __int128 prod = (unsigned __int128)G_mitm_A1[mc->idx] * (unsigned __int128)G_mitm_A2[r2];
        u256_add_u128(&mc->sum, prod);
        mc->idx++;
        return;
    }
    int max_after = G_max_rem[a + 1];
    int h_lo = rem - max_after;
    if (h_lo < 0) h_lo = 0;
    int hl = G_hlim[a][mu];
    int h_hi = hl < rem ? hl : rem;
    for (int h = h_lo; h <= h_hi; h++) {
        int xh = G_chain_x[a][h];
        int nmu = xh < mu ? xh : mu;
        if (get_cnt(a + 1, rem - h, nmu) > 0) {
            mc->h[a] = h;
            dfs_mitm_ctx(mc, a + 1, nmu, rem - h);
        }
    }
}

static void *mitm_worker(void *arg) {
    MitmCtx *mc = (MitmCtx *)arg;
    mc->sum.lo = 0; mc->sum.hi = 0;
    for (int ji = mc->start_job; ji < mc->end_job; ji++) {
        const PrefixJob *jb = &G_jobs[ji];
        for (int i = 0; i < mc->depth; i++) mc->h[i] = jb->h[i];
        mc->idx = jb->idx_I;
        dfs_mitm_ctx(mc, mc->depth, jb->mu_I, jb->rem_I);
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <points_file> [threads=1|2] [verbose=0|1] [force_no_mitm=0|1]\n", argv[0]);
        return 1;
    }
    int nthreads = (argc >= 3) ? atoi(argv[2]) : 2;
    int verbose = (argc >= 4) ? atoi(argv[3]) : 0;
    int force_no_mitm = (argc >= 5) ? atoi(argv[4]) : 0;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 2) {
        fprintf(stderr, "Note: capping threads from %d to 2\n", nthreads);
        nthreads = 2;
    }

    FILE *fp = fopen(argv[1], "r");
    REQUIRE(fp != NULL, "failed to open points file");
    Pt pts[MAX_N];
    int n = 0;
    int rx = 0, ry = 0;
    while (1) {
        int got = fscanf(fp, "%d %d", &rx, &ry);
        if (got == 2) {
            REQUIRE(n < MAX_N, "input point count exceeds MAX_N");
            pts[n].x = rx;
            pts[n].y = ry;
            n++;
        } else if (got == EOF) {
            break;
        } else {
            REQUIRE(0, "malformed token in points file");
        }
    }
    fclose(fp);
    REQUIRE(n >= 2, "poset must have at least 2 points");
    G_n = n;

    int xs[MAX_N];
    for (int i = 0; i < n; i++) xs[i] = pts[i].x;
    qsort(xs, (size_t)n, sizeof(int), cmp_int);
    int ux[MAX_U], U = 0;
    for (int i = 0; i < n; i++) {
        if (i == 0 || xs[i] != xs[i - 1]) {
            REQUIRE(U < MAX_U, "distinct x count exceeds MAX_U");
            ux[U++] = xs[i];
        }
    }
    G_U = U;

    int64_t min_x = pts[0].x, max_x = pts[0].x, min_y = pts[0].y, max_y = pts[0].y;
    for (int i = 1; i < n; i++) {
        if (pts[i].x < min_x) min_x = pts[i].x;
        if (pts[i].x > max_x) max_x = pts[i].x;
        if (pts[i].y < min_y) min_y = pts[i].y;
        if (pts[i].y > max_y) max_y = pts[i].y;
    }

    /* Sort by (y, x) and reject duplicate points unconditionally */
    qsort(pts, (size_t)n, sizeof(Pt), cmp_pt_yx);
    for (int i = 1; i < n; i++) {
        REQUIRE(!(pts[i].x == pts[i - 1].x && pts[i].y == pts[i - 1].y),
                "duplicate point detected in input");
    }

    int64_t cx = min_x + max_x, cy = min_y + max_y;
    int centrally_sym = force_no_mitm ? 0 : 1;
    if (centrally_sym) {
        for (int i = 0; i < n; i++) {
            int64_t tx = cx - (int64_t)pts[i].x, ty = cy - (int64_t)pts[i].y;
            int found = 0;
            for (int j = 0; j < n; j++) {
                if ((int64_t)pts[j].x == tx && (int64_t)pts[j].y == ty) { found = 1; break; }
            }
            if (!found) { centrally_sym = 0; break; }
        }
    }

    int m = 0;
    for (int i = 0; i < n; ) {
        int j = i;
        while (j < n && pts[j].y == pts[i].y) j++;
        REQUIRE(m < MAX_M, "chain count exceeds MAX_M");
        int L = j - i;
        REQUIRE(L <= MAX_L, "chain length exceeds MAX_L");
        G_len[m] = L;
        for (int k = i; k < j; k++) {
            int lo = 0, hi = U - 1, idx = -1;
            while (lo <= hi) {
                int mid = (lo + hi) / 2;
                if (ux[mid] == pts[k].x) { idx = mid; break; }
                else if (ux[mid] < pts[k].x) lo = mid + 1;
                else hi = mid - 1;
            }
            REQUIRE(idx >= 0, "x coordinate lookup failed");
            G_chain_x[m][k - i] = idx;
        }
        G_chain_x[m][L] = G_U;
        m++;
        i = j;
    }
    G_m = m;
    REQUIRE(G_m >= 1, "poset has zero chains");
    if (centrally_sym) {
        for (int k = 0; k < G_m; k++) {
            REQUIRE(G_len[k] == G_len[G_m - 1 - k], "centrally symmetric chain lengths must be palindromic");
        }
    }
    G_max_rem[m] = 0;
    for (int a = m - 1; a >= 0; a--) G_max_rem[a] = G_max_rem[a + 1] + G_len[a];

    int smax = centrally_sym ? (n + 1) / 2 : n;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    build_cnt(smax);

    uint64_t ideals_up_to_smax = 0, max_w = 0;
    for (int s = 0; s <= smax; s++) {
        uint64_t w = get_cnt(0, s, G_U);
        ideals_up_to_smax += w;
        if (w > max_w) max_w = w;
    }

    val_t *prev = (val_t *)malloc(sizeof(val_t));
    REQUIRE(prev != NULL, "malloc failed for level 0");
    prev[0] = 1;
    val_t max_prev = 1;
    uint64_t W_prev = 1;
    int shift_prev = 0;
    int shift_s1 = 0;
    val_t *saved_s1 = NULL;
    int s1 = n / 2;
    int s2 = n - s1;

    /* Each of the G_m constant-y rows is a chain, so every ideal has <= G_m lower covers. */
    val_t safe_lim = (val_t)(VAL_MAX / (uint64_t)G_m);

    for (int s = 1; s <= smax; s++) {
        int d = 0;
        while ((max_prev >> d) > safe_lim) d++;
        if (d > 0) {
            for (uint64_t i = 0; i < W_prev; i++) prev[i] >>= d;
            shift_prev += d;
            if (prev == saved_s1) shift_s1 += d;
            max_prev >>= d;
        }

        uint64_t W = get_cnt(0, s, G_U);
        val_t *cur = (val_t *)calloc((size_t)W, sizeof(val_t));
        REQUIRE(cur != NULL, "calloc failed for level cur");

        if (nthreads == 1 || W < 50000 || G_m < 6) {
            step_same_prefix(0, G_U, s, 0, 0, prev, cur);
            val_t mv = 0;
            for (uint64_t i = 0; i < W; i++) if (cur[i] > mv) mv = cur[i];
            max_prev = mv;
        } else {
            int depth = G_m >= 10 ? 5 : (G_m >= 8 ? 4 : 3);
            G_njobs = 0;
            int h_buf[6] = {0, 0, 0, 0, 0, 0};
            collect_jobs(0, depth, G_U, s, 0, 0, h_buf);
            if (G_njobs < 2) {
                step_same_prefix(0, G_U, s, 0, 0, prev, cur);
                val_t mv = 0;
                for (uint64_t i = 0; i < W; i++) if (cur[i] > mv) mv = cur[i];
                max_prev = mv;
            } else {
                uint64_t half = W / 2, acc = 0;
                int sp = 0;
                for (int ji = 0; ji < G_njobs; ji++) {
                    if (acc + G_jobs[ji].w_I >= half && ji > 0) { sp = ji; break; }
                    acc += G_jobs[ji].w_I;
                    sp = ji + 1;
                }
                if (sp <= 0) sp = 1;
                if (sp >= G_njobs) sp = G_njobs - 1;
                WorkerCtx c0 = { s, depth, 0, sp, prev, cur, 0 };
                WorkerCtx c1 = { s, depth, sp, G_njobs, prev, cur, 0 };
                pthread_t th;
                REQUIRE(pthread_create(&th, NULL, worker_run, &c1) == 0, "pthread_create failed in worker");
                worker_run(&c0);
                REQUIRE(pthread_join(th, NULL) == 0, "pthread_join failed in worker");
                max_prev = c0.max_val > c1.max_val ? c0.max_val : c1.max_val;
            }
        }

        if (verbose && (s % 10 == 0 || s == smax)) {
            clock_gettime(CLOCK_MONOTONIC, &t1);
            long ms = (t1.tv_sec - t0.tv_sec) * 1000L + (t1.tv_nsec - t0.tv_nsec) / 1000000L;
            fprintf(stderr, "  level s=%3d/%3d W=%12llu shift=%4d max=%llu t=%ldms\n",
                    s, smax, (unsigned long long)W, shift_prev, (unsigned long long)max_prev, ms);
        }

        if (centrally_sym && s == s1 && s1 < s2) {
            free(prev);
            saved_s1 = cur;
            shift_s1 = shift_prev;
            prev = cur;
        } else {
            if (prev != saved_s1) free(prev);
            prev = cur;
        }
        W_prev = W;
    }

    u256_t final_mant = {0, 0};
    int final_shift = 0;
    if (centrally_sym) {
        G_mitm_s2 = s2;
        if (s1 == s2) {
            G_mitm_A1 = prev; G_mitm_A2 = prev; final_shift = shift_prev + shift_prev;
        } else {
            REQUIRE(saved_s1 != NULL, "saved_s1 missing for odd-n MITM");
            G_mitm_A1 = saved_s1; G_mitm_A2 = prev; final_shift = shift_s1 + shift_prev;
        }
        uint64_t W1 = get_cnt(0, s1, G_U);
        int depth = G_m >= 10 ? 5 : (G_m >= 8 ? 4 : 1);
        G_njobs = 0;
        int h_buf[6] = {0, 0, 0, 0, 0, 0};
        collect_jobs(0, depth, G_U, s1, 0, 0, h_buf);
        if (nthreads == 1 || W1 < 50000 || G_njobs < 2) {
            MitmCtx mc; mc.depth = depth; mc.start_job = 0; mc.end_job = G_njobs;
            mitm_worker(&mc);
            final_mant = mc.sum;
        } else {
            uint64_t half = W1 / 2, acc = 0;
            int sp = 0;
            for (int ji = 0; ji < G_njobs; ji++) {
                if (acc + G_jobs[ji].w_I >= half && ji > 0) { sp = ji; break; }
                acc += G_jobs[ji].w_I;
                sp = ji + 1;
            }
            if (sp <= 0) sp = 1;
            if (sp >= G_njobs) sp = G_njobs - 1;
            MitmCtx m0, m1;
            m0.depth = depth; m0.start_job = 0; m0.end_job = sp;
            m1.depth = depth; m1.start_job = sp; m1.end_job = G_njobs;
            pthread_t th;
            REQUIRE(pthread_create(&th, NULL, mitm_worker, &m1) == 0, "pthread_create failed in mitm");
            mitm_worker(&m0);
            REQUIRE(pthread_join(th, NULL) == 0, "pthread_join failed in mitm");
            final_mant = m0.sum;
            u256_add_u128(&final_mant, m1.sum.lo);
            final_mant.hi += m1.sum.hi;
        }
    } else {
        final_mant.lo = prev[0];
        final_shift = shift_prev;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    long elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000L + (t1.tv_nsec - t0.tv_nsec) / 1000000L;

    printf("bound=lower n=%d m=%d U=%d csym=%d smax=%d bits=%d ideals_le_smax=%llu max_w=%llu total_shift=%d mant=",
           n, m, U, centrally_sym, smax, (int)(sizeof(val_t) * 8),
           (unsigned long long)ideals_up_to_smax, (unsigned long long)max_w, final_shift);
    print_u256(final_mant);
    printf(" ms=%ld\n", elapsed_ms);

    if (saved_s1 && saved_s1 != prev) free(saved_s1);
    free(prev);
    free(G_cnt);
    free(G_jobs);
    return 0;
}
