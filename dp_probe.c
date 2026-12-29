/* dp_probe.c - Ultra-fast zero-float exact floor-shifted integer DP for 2D posets.
 * Optimizations:
 *   1. Meet-in-the-middle for centrally symmetric posets (S = -S): 2x speedup + half levels.
 *   2. Precomputed SKIP[a][mu][rem][h] table: eliminates inner t loop completely.
 *   3. Early-exit suffix-rank reuse: as soon as mu' == mu_orig[a+1], adds (cur_idx - pref_rank_s[a+1]) in O(1)!
 *   4. Lock-free 2-thread parallel PULL DFS with sequential writes.
 *   5. ZERO floating-point arithmetic anywhere! Every step obeys exact integer floor-shift invariant.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <assert.h>

#define MAX_M 160
#define MAX_U 256
#define MAX_N 512
#define MAX_L 32

typedef struct {
    int x, y;
} Pt;

static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static int cmp_pt_yx(const void *a, const void *b) {
    const Pt *p = (const Pt *)a, *q = (const Pt *)b;
    if (p->y != q->y) return (p->y > q->y) - (p->y < q->y);
    return (p->x > q->x) - (p->x < q->x);
}

static int G_n;
static int G_m;
static int G_U;
static int G_len[MAX_M];
static int G_chain_x[MAX_M][MAX_L + 1]; /* G_chain_x[a][L] = G_U (+inf) sentinel! */
static int G_max_rem[MAX_M + 1];
static int G_Smax;
static int G_Lmax;

/* CNT[a][mu][rem] */
static uint64_t *G_cnt = NULL;
static size_t G_cnt_stride_a;
static size_t G_cnt_stride_mu;

/* SKIP[a][mu][rem][h] = sum_{t=0}^{h-1} CNT[a+1][min(mu, x[a][t])][rem - t] */
static uint64_t *G_skip = NULL;
static size_t G_skip_stride_a;
static size_t G_skip_stride_mu;
static size_t G_skip_stride_rem;

static inline uint64_t get_cnt(int a, int mu, int rem) {
    return G_cnt[(size_t)a * G_cnt_stride_a + (size_t)mu * G_cnt_stride_mu + (size_t)rem];
}
static inline void set_cnt(int a, int mu, int rem, uint64_t val) {
    G_cnt[(size_t)a * G_cnt_stride_a + (size_t)mu * G_cnt_stride_mu + (size_t)rem] = val;
}
static inline uint64_t get_skip(int a, int mu, int rem, int h) {
    return G_skip[(size_t)a * G_skip_stride_a + (size_t)mu * G_skip_stride_mu + (size_t)rem * G_skip_stride_rem + (size_t)h];
}

static void build_tables(int smax) {
    G_Smax = smax;
    G_cnt_stride_mu = (size_t)(smax + 1);
    G_cnt_stride_a  = (size_t)(G_U + 1) * G_cnt_stride_mu;
    size_t total_cnt = (size_t)(G_m + 1) * G_cnt_stride_a;
    G_cnt = (uint64_t *)calloc(total_cnt, sizeof(uint64_t));
    assert(G_cnt != NULL);

    for (int mu = 0; mu <= G_U; mu++) set_cnt(G_m, mu, 0, 1ULL);
    for (int a = G_m - 1; a >= 0; a--) {
        int L = G_len[a];
        int max_r = G_max_rem[a] < smax ? G_max_rem[a] : smax;
        for (int mu = 0; mu <= G_U; mu++) {
            int h_lim = 0;
            while (h_lim < L && G_chain_x[a][h_lim] <= mu) h_lim++;
            for (int rem = 0; rem <= max_r; rem++) {
                uint64_t sum = 0;
                int h_top = h_lim < rem ? h_lim : rem;
                for (int h = 0; h <= h_top; h++) {
                    int xh = G_chain_x[a][h];
                    int nmu = xh < mu ? xh : mu;
                    sum += get_cnt(a + 1, nmu, rem - h);
                }
                set_cnt(a, mu, rem, sum);
            }
        }
    }

    G_skip_stride_rem = (size_t)(G_Lmax + 1);
    G_skip_stride_mu  = (size_t)(smax + 1) * G_skip_stride_rem;
    G_skip_stride_a   = (size_t)(G_U + 1) * G_skip_stride_mu;
    size_t total_skip = (size_t)G_m * G_skip_stride_a;
    G_skip = (uint64_t *)calloc(total_skip, sizeof(uint64_t));
    assert(G_skip != NULL);

    for (int a = 0; a < G_m; a++) {
        int L = G_len[a];
        for (int mu = 0; mu <= G_U; mu++) {
            for (int rem = 0; rem <= smax; rem++) {
                uint64_t acc = 0;
                size_t base = (size_t)a * G_skip_stride_a + (size_t)mu * G_skip_stride_mu + (size_t)rem * G_skip_stride_rem;
                G_skip[base + 0] = 0;
                for (int h = 1; h <= L; h++) {
                    int t = h - 1;
                    if (t <= rem && (t == 0 || G_chain_x[a][t - 1] <= mu)) {
                        int xt = G_chain_x[a][t];
                        int nmu = xt < mu ? xt : mu;
                        acc += get_cnt(a + 1, nmu, rem - t);
                    }
                    G_skip[base + h] = acc;
                }
            }
        }
    }
}

static inline uint64_t rank_full(const int *h, int rem) {
    uint64_t r = 0;
    int mu = G_U;
    for (int a = 0; a < G_m; a++) {
        int ha = h[a];
        r += get_skip(a, mu, rem, ha);
        int xh = G_chain_x[a][ha];
        if (xh < mu) mu = xh;
        rem -= ha;
    }
    return r;
}

typedef struct {
    int h_pref[5];
    int mu;
    int rem;
    uint64_t rank_start;
} PrefixTask;

static PrefixTask *G_tasks = NULL;
static int G_ntasks = 0;
static int G_task_cap = 0;

static void collect_tasks_dfs(int a, int depth, int mu, int rem, uint64_t rank_acc, int *h_pref) {
    if (a == depth) {
        if (get_cnt(a, mu, rem) == 0) return;
        if (G_ntasks == G_task_cap) {
            G_task_cap = G_task_cap ? G_task_cap * 2 : 1024;
            G_tasks = (PrefixTask *)realloc(G_tasks, (size_t)G_task_cap * sizeof(PrefixTask));
        }
        PrefixTask *tk = &G_tasks[G_ntasks++];
        for (int i = 0; i < depth; i++) tk->h_pref[i] = h_pref[i];
        tk->mu = mu;
        tk->rem = rem;
        tk->rank_start = rank_acc;
        return;
    }
    int L = G_len[a];
    int h_top = rem < L ? rem : L;
    uint64_t r = rank_acc;
    for (int h = 0; h <= h_top; h++) {
        if (h > 0 && G_chain_x[a][h - 1] > mu) break;
        int xh = G_chain_x[a][h];
        int nmu = xh < mu ? xh : mu;
        uint64_t c = get_cnt(a + 1, nmu, rem - h);
        if (c > 0) {
            h_pref[a] = h;
            collect_tasks_dfs(a + 1, depth, nmu, rem - h, r, h_pref);
            r += c;
        }
    }
}

typedef struct {
    const uint32_t *prev;
    uint32_t *cur;
    int s;
    int shift_d;
    uint32_t max_val;
    int h[MAX_M];
    int pref_mu[MAX_M + 1];        /* mu entering chain a in h */
    int pref_rem[MAX_M + 1];       /* rem entering chain a in h */
    uint64_t pref_rank_s[MAX_M + 1];    /* prefix rank of h in level s */
    uint64_t pref_rank_prev[MAX_M + 1]; /* prefix rank of h[0..a-1] in level s-1 */
    uint64_t cur_idx;
} DfsState;

static void dfs_fill(DfsState *st, int a, int mu, int rem) {
    if (a == G_m) {
        uint64_t acc = 0;
        int max_sel = -1;
        uint64_t cidx = st->cur_idx;
        for (int k = G_m - 1; k >= 0; k--) {
            int hk = st->h[k];
            if (hk > 0) {
                int xk = G_chain_x[k][hk - 1];
                if (xk >= max_sel) {
                    /* Rank h - e_k in level s-1! */
                    int mu_k = st->pref_mu[k];
                    int rem_prev_k = st->pref_rem[k] - 1;
                    uint64_t r = st->pref_rank_prev[k] + get_skip(k, mu_k, rem_prev_k, hk - 1);
                    int nmu = xk < mu_k ? xk : mu_k;
                    int b = k + 1;
                    while (b < G_m) {
                        if (nmu == st->pref_mu[b]) {
                            /* Suffix matches h exactly! O(1) finish! */
                            r += cidx - st->pref_rank_s[b];
                            break;
                        }
                        int hb = st->h[b];
                        r += get_skip(b, nmu, st->pref_rem[b], hb);
                        int xb = G_chain_x[b][hb];
                        if (xb < nmu) nmu = xb;
                        b++;
                    }
                    acc += st->prev[r];
                }
                if (xk > max_sel) max_sel = xk;
            }
        }
        uint64_t shifted = acc >> st->shift_d;
        assert(shifted <= 0xFFFFFFFFULL);
        uint32_t v = (uint32_t)shifted;
        st->cur[cidx] = v;
        st->cur_idx = cidx + 1;
        if (v > st->max_val) st->max_val = v;
        return;
    }

    int L = G_len[a];
    int h_lo = rem - G_max_rem[a + 1];
    if (h_lo < 0) h_lo = 0;
    int h_hi = rem < L ? rem : L;
    st->pref_mu[a] = mu;
    st->pref_rem[a] = rem;
    uint64_t base_rs = st->pref_rank_s[a];
    uint64_t base_rp = st->pref_rank_prev[a];
    int rem_prev = rem - 1;

    for (int h = h_lo; h <= h_hi; h++) {
        if (h > 0 && G_chain_x[a][h - 1] > mu) break;
        int xh = G_chain_x[a][h];
        int nmu = xh < mu ? xh : mu;
        uint64_t c = get_cnt(a + 1, nmu, rem - h);
        if (c > 0) {
            st->h[a] = h;
            st->pref_rank_s[a + 1] = base_rs + get_skip(a, mu, rem, h);
            st->pref_rank_prev[a + 1] = base_rp + (rem_prev >= 0 ? get_skip(a, mu, rem_prev, h) : 0);
            dfs_fill(st, a + 1, nmu, rem - h);
        }
    }
}

typedef struct {
    int s;
    int shift_d;
    const uint32_t *prev;
    uint32_t *cur;
    uint32_t max_written;
    int split_depth;
    int start_task;
    int end_task;
} LevelCtx;

static void *worker_fn(void *arg) {
    LevelCtx *ctx = (LevelCtx *)arg;
    DfsState st;
    st.prev = ctx->prev;
    st.cur = ctx->cur;
    st.s = ctx->s;
    st.shift_d = ctx->shift_d;
    st.max_val = 0;

    for (int ti = ctx->start_task; ti < ctx->end_task; ti++) {
        const PrefixTask *tk = &G_tasks[ti];
        int mu = G_U;
        int rem = ctx->s;
        uint64_t rs = 0, rp = 0;
        for (int a = 0; a < ctx->split_depth; a++) {
            int ha = tk->h_pref[a];
            st.h[a] = ha;
            st.pref_mu[a] = mu;
            st.pref_rem[a] = rem;
            st.pref_rank_s[a] = rs;
            st.pref_rank_prev[a] = rp;
            rs += get_skip(a, mu, rem, ha);
            if (rem - 1 >= 0) rp += get_skip(a, mu, rem - 1, ha);
            int xh = G_chain_x[a][ha];
            if (xh < mu) mu = xh;
            rem -= ha;
        }
        st.pref_rank_s[ctx->split_depth] = rs;
        st.pref_rank_prev[ctx->split_depth] = rp;
        st.cur_idx = tk->rank_start;
        dfs_fill(&st, ctx->split_depth, tk->mu, tk->rem);
    }
    ctx->max_written = st.max_val;
    return NULL;
}

static unsigned __int128 G_mitm_sum = 0;
static const uint32_t *G_mitm_A1 = NULL;
static const uint32_t *G_mitm_A2 = NULL;
static int G_mitm_s2 = 0;
static uint64_t G_mitm_idx = 0;
static int G_mitm_h[MAX_M];
static int G_mitm_hc[MAX_M];

static void dfs_mitm(int a, int mu, int rem) {
    if (a == G_m) {
        for (int k = 0; k < G_m; k++) G_mitm_hc[k] = G_len[k] - G_mitm_h[G_m - 1 - k];
        uint64_t r2 = rank_full(G_mitm_hc, G_mitm_s2);
        G_mitm_sum += (unsigned __int128)G_mitm_A1[G_mitm_idx] * (unsigned __int128)G_mitm_A2[r2];
        G_mitm_idx++;
        return;
    }
    int L = G_len[a];
    int h_lo = rem - G_max_rem[a + 1];
    if (h_lo < 0) h_lo = 0;
    int h_hi = rem < L ? rem : L;
    for (int h = h_lo; h <= h_hi; h++) {
        if (h > 0 && G_chain_x[a][h - 1] > mu) break;
        int xh = G_chain_x[a][h];
        int nmu = xh < mu ? xh : mu;
        if (get_cnt(a + 1, nmu, rem - h) > 0) {
            G_mitm_h[a] = h;
            dfs_mitm(a + 1, nmu, rem - h);
        }
    }
}

static void print_u128(unsigned __int128 v) {
    char buf[64];
    int pos = 0;
    if (v == 0) { putchar('0'); return; }
    while (v > 0) { buf[pos++] = (char)('0' + (int)(v % 10)); v /= 10; }
    while (pos > 0) putchar(buf[--pos]);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <points_file> [threads=2]\n", argv[0]); return 1; }
    int nthreads = (argc >= 3) ? atoi(argv[2]) : 2;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 2) nthreads = 2;

    FILE *fp = fopen(argv[1], "r");
    assert(fp != NULL);
    Pt pts[MAX_N];
    int n = 0;
    while (fscanf(fp, "%d %d", &pts[n].x, &pts[n].y) == 2) { n++; assert(n < MAX_N); }
    fclose(fp);
    G_n = n;

    int xs[MAX_N];
    for (int i = 0; i < n; i++) xs[i] = pts[i].x;
    qsort(xs, n, sizeof(int), cmp_int);
    int ux[MAX_U], U = 0;
    for (int i = 0; i < n; i++) {
        if (i == 0 || xs[i] != xs[i - 1]) { assert(U < MAX_U); ux[U++] = xs[i]; }
    }
    G_U = U;

    int min_x = pts[0].x, max_x = pts[0].x, min_y = pts[0].y, max_y = pts[0].y;
    for (int i = 1; i < n; i++) {
        if (pts[i].x < min_x) min_x = pts[i].x;
        if (pts[i].x > max_x) max_x = pts[i].x;
        if (pts[i].y < min_y) min_y = pts[i].y;
        if (pts[i].y > max_y) max_y = pts[i].y;
    }
    int cx = min_x + max_x, cy = min_y + max_y;
    int centrally_sym = 1;
    for (int i = 0; i < n; i++) {
        int tx = cx - pts[i].x, ty = cy - pts[i].y;
        int found = 0;
        for (int j = 0; j < n; j++) { if (pts[j].x == tx && pts[j].y == ty) { found = 1; break; } }
        if (!found) { centrally_sym = 0; break; }
    }

    qsort(pts, n, sizeof(Pt), cmp_pt_yx);
    int m = 0;
    G_Lmax = 0;
    for (int i = 0; i < n; ) {
        int j = i;
        while (j < n && pts[j].y == pts[i].y) j++;
        assert(m < MAX_M);
        int L = j - i;
        assert(L <= MAX_L);
        G_len[m] = L;
        if (L > G_Lmax) G_Lmax = L;
        for (int k = i; k < j; k++) {
            int lo = 0, hi = U - 1, idx = -1;
            while (lo <= hi) {
                int mid = (lo + hi) / 2;
                if (ux[mid] == pts[k].x) { idx = mid; break; }
                else if (ux[mid] < pts[k].x) lo = mid + 1;
                else hi = mid - 1;
            }
            assert(idx >= 0);
            G_chain_x[m][k - i] = idx;
        }
        G_chain_x[m][L] = G_U; /* +inf sentinel */
        m++;
        i = j;
    }
    G_m = m;
    G_max_rem[m] = 0;
    for (int a = m - 1; a >= 0; a--) G_max_rem[a] = G_max_rem[a + 1] + G_len[a];

    int smax = centrally_sym ? (n + 1) / 2 : n;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    build_tables(smax);

    uint64_t half_ideals = 0, max_w = 0;
    for (int s = 0; s <= smax; s++) {
        uint64_t w = get_cnt(0, G_U, s);
        half_ideals += w;
        if (w > max_w) max_w = w;
    }

    uint32_t *prev = (uint32_t *)malloc(sizeof(uint32_t));
    assert(prev != NULL);
    prev[0] = 1;
    uint32_t max_prev = 1;
    int shift_prev = 0;
    int shift_s1 = 0;
    uint32_t *saved_s1 = NULL;
    int s1 = n / 2;
    int s2 = n - s1;

    for (int s = 1; s <= smax; s++) {
        uint64_t W = get_cnt(0, G_U, s);
        uint32_t *cur = (uint32_t *)malloc((size_t)W * sizeof(uint32_t));
        assert(cur != NULL);

        int d = 0;
        uint64_t upper = (uint64_t)max_prev * (uint64_t)G_m;
        while ((upper >> d) > 0xE0000000ULL) d++;

        int split_depth = G_m >= 4 ? 4 : 1;
        G_ntasks = 0;
        int h_pref[5] = {0, 0, 0, 0, 0};
        collect_tasks_dfs(0, split_depth, G_U, s, 0, h_pref);

        if (nthreads == 1 || W < 50000 || G_ntasks < 2) {
            LevelCtx ctx = { s, d, prev, cur, 0, split_depth, 0, G_ntasks };
            worker_fn(&ctx);
            max_prev = ctx.max_written;
        } else {
            uint64_t half = W / 2, acc_w = 0;
            int split_ti = 0;
            for (int ti = 0; ti < G_ntasks; ti++) {
                uint64_t tw = get_cnt(split_depth, G_tasks[ti].mu, G_tasks[ti].rem);
                if (acc_w + tw >= half && ti > 0) { split_ti = ti; break; }
                acc_w += tw;
                split_ti = ti + 1;
            }
            if (split_ti <= 0) split_ti = 1;
            if (split_ti >= G_ntasks) split_ti = G_ntasks - 1;
            LevelCtx c0 = { s, d, prev, cur, 0, split_depth, 0, split_ti };
            LevelCtx c1 = { s, d, prev, cur, 0, split_depth, split_ti, G_ntasks };
            pthread_t th;
            pthread_create(&th, NULL, worker_fn, &c1);
            worker_fn(&c0);
            pthread_join(th, NULL);
            max_prev = c0.max_written > c1.max_written ? c0.max_written : c1.max_written;
        }

        shift_prev += d;
        if (centrally_sym && s == s1 && s1 < s2) {
            free(prev);
            saved_s1 = cur;
            shift_s1 = shift_prev;
            prev = cur;
        } else {
            if (prev != saved_s1) free(prev);
            prev = cur;
        }
    }

    unsigned __int128 final_mant = 0;
    int final_shift = 0;
    if (centrally_sym) {
        G_mitm_sum = 0;
        G_mitm_idx = 0;
        G_mitm_s2 = s2;
        if (s1 == s2) {
            G_mitm_A1 = prev; G_mitm_A2 = prev; final_shift = shift_prev + shift_prev;
        } else {
            G_mitm_A1 = saved_s1; G_mitm_A2 = prev; final_shift = shift_s1 + shift_prev;
        }
        dfs_mitm(0, G_U, s1);
        final_mant = G_mitm_sum;
    } else {
        final_mant = prev[0];
        final_shift = shift_prev;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    long elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000L + (t1.tv_nsec - t0.tv_nsec) / 1000000L;

    printf("n=%d m=%d U=%d csym=%d smax=%d half_ideals=%llu max_w=%llu shift=%d mant=",
           n, m, U, centrally_sym, smax,
           (unsigned long long)half_ideals, (unsigned long long)max_w, final_shift);
    print_u128(final_mant);
    printf(" ms=%ld\n", elapsed_ms);

    if (saved_s1 && saved_s1 != prev) free(saved_s1);
    free(prev);
    free(G_cnt);
    free(G_skip);
    free(G_tasks);
    return 0;
}
