#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GRID_SIZE 6
#define NUM_CELLS 36
#define NUM_TUPLE6 9
#define NUM_TUPLE4 3
#define NUM_SYMS 8
#define CANON6_STATES 1126
#define CANON4_STATES 52
#define TOTAL_NTUPLE_WEIGHTS (NUM_TUPLE6 * CANON6_STATES + NUM_TUPLE4 * CANON4_STATES)
#define NUM_LOOKUPS (NUM_TUPLE6 * NUM_SYMS + NUM_TUPLE4 * NUM_SYMS)
#define NUM_FEATURES 26

typedef struct {
    uint64_t state;
} SplitMix64;

static inline uint64_t sm64_next(SplitMix64 *rng) {
    rng->state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng->state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void sm64_next_piece(SplitMix64 *rng, uint8_t *c1, uint8_t *c2, uint8_t *is_h) {
    uint64_t r = sm64_next(rng);
    *c1 = (uint8_t)(((r >> 16) & 3ULL) + 1ULL);
    *c2 = (uint8_t)(((r >> 20) & 3ULL) + 1ULL);
    *is_h = (uint8_t)((r >> 24) & 1ULL);
}

typedef struct {
    uint8_t board[NUM_CELLS];
    int32_t remaining;
    uint8_t c1;
    uint8_t c2;
    uint8_t is_h;
    uint8_t done;
    uint8_t won;
    int32_t moves;
    int32_t cleared_total;
} GameState;

static inline int get_legal_moves(const uint8_t *b, uint8_t is_h, int *out_moves) {
    int count = 0;
    if (is_h) {
        for (int y = 0; y < GRID_SIZE; y++) {
            int base = y * GRID_SIZE;
            for (int x = 0; x < GRID_SIZE - 1; x++) {
                int idx = base + x;
                if (b[idx] == 0 && b[idx + 1] == 0) out_moves[count++] = idx;
            }
        }
    } else {
        for (int idx = GRID_SIZE; idx < NUM_CELLS; idx++) {
            if (b[idx] == 0 && b[idx - GRID_SIZE] == 0) out_moves[count++] = idx;
        }
    }
    return count;
}

static inline int count_legal_moves(const uint8_t *b, uint8_t is_h) {
    int count = 0;
    if (is_h) {
        for (int y = 0; y < GRID_SIZE; y++) {
            int base = y * GRID_SIZE;
            for (int x = 0; x < GRID_SIZE - 1; x++) {
                int idx = base + x;
                if (b[idx] == 0 && b[idx + 1] == 0) count++;
            }
        }
    } else {
        for (int idx = GRID_SIZE; idx < NUM_CELLS; idx++) {
            if (b[idx] == 0 && b[idx - GRID_SIZE] == 0) count++;
        }
    }
    return count;
}

static inline int apply_place_and_clear(uint8_t *b, int idx, uint8_t c1, uint8_t c2, uint8_t is_h) {
    if (is_h) {
        b[idx] = c1;
        b[idx + 1] = c2;
    } else {
        b[idx - GRID_SIZE] = c2;
        b[idx] = c1;
    }

    uint64_t clear_mask = 0;
    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        int x = 0;
        while (x < GRID_SIZE) {
            uint8_t v = b[base + x];
            if (v == 0) { x++; continue; }
            int end = x + 1;
            while (end < GRID_SIZE && b[base + end] == v) end++;
            if (end - x >= 3) {
                for (int k = x; k < end; k++) clear_mask |= (1ULL << (base + k));
            }
            x = end;
        }
    }
    for (int x = 0; x < GRID_SIZE; x++) {
        int y = 0;
        while (y < GRID_SIZE) {
            uint8_t v = b[y * GRID_SIZE + x];
            if (v == 0) { y++; continue; }
            int end = y + 1;
            while (end < GRID_SIZE && b[end * GRID_SIZE + x] == v) end++;
            if (end - y >= 3) {
                for (int k = y; k < end; k++) clear_mask |= (1ULL << (k * GRID_SIZE + x));
            }
            y = end;
        }
    }
    if (clear_mask == 0) return 0;
    int cleared = __builtin_popcountll(clear_mask);
    uint64_t m = clear_mask;
    while (m) {
        int bit = __builtin_ctzll(m);
        b[bit] = 0;
        m &= (m - 1);
    }
    return cleared;
}

static inline int add_piece(GameState *gs, SplitMix64 *rng) {
    uint8_t c1, c2, is_h;
    sm64_next_piece(rng, &c1, &c2, &is_h);
    if (count_legal_moves(gs->board, is_h) > 0) {
        gs->c1 = c1; gs->c2 = c2; gs->is_h = is_h; return 1;
    }
    is_h = (uint8_t)(!is_h);
    if (count_legal_moves(gs->board, is_h) > 0) {
        gs->c1 = c1; gs->c2 = c2; gs->is_h = is_h; return 1;
    }
    gs->done = 1; gs->won = 0; return 0;
}

static inline void init_game(GameState *gs, SplitMix64 *rng, uint64_t seed, int mode, int target) {
    memset(gs, 0, sizeof(GameState));
    rng->state = seed;
    gs->remaining = target;
    if (mode == 1) {
        gs->board[14] = 1; gs->board[15] = 1;
        gs->c1 = 1; gs->c2 = 2; gs->is_h = 0;
    } else {
        add_piece(gs, rng);
    }
}

static inline int step_game(GameState *gs, SplitMix64 *rng, int idx) {
    int cleared = apply_place_and_clear(gs->board, idx, gs->c1, gs->c2, gs->is_h);
    gs->moves++;
    if (cleared > 0) {
        gs->cleared_total += cleared;
        gs->remaining -= cleared;
        if (gs->remaining <= 0) {
            gs->remaining = 0; gs->done = 1; gs->won = 1;
            return cleared;
        }
    }
    add_piece(gs, rng);
    return cleared;
}

/* Global canonicalization tables */
static uint16_t CANON6_LUT[15625];
static uint16_t CANON4_LUT[625];
static int TUPLE6_CELLS[NUM_TUPLE6][NUM_SYMS][6];
static int TUPLE4_CELLS[NUM_TUPLE4][NUM_SYMS][4];
static int TUPLE6_OFFSET[NUM_TUPLE6];
static int TUPLE4_OFFSET[NUM_TUPLE4];
static int TABLES_INITIALIZED = 0;

static inline int sym_transform(int x, int y, int sym) {
    int nx = x, ny = y;
    if (sym & 4) { int t = nx; nx = ny; ny = t; } /* transpose */
    int rot = sym & 3;
    for (int r = 0; r < rot; r++) {
        int tx = GRID_SIZE - 1 - ny;
        int ty = nx;
        nx = tx; ny = ty;
    }
    return ny * GRID_SIZE + nx;
}

void ntuple_init_tables(void) {
    if (TABLES_INITIALIZED) return;

    /* Canonicalize 6-tuples */
    int canon6_map[15625];
    memset(canon6_map, -1, sizeof(canon6_map));
    int next_id6 = 0;
    for (int raw = 0; raw < 15625; raw++) {
        int d[6];
        int tmp = raw;
        for (int k = 0; k < 6; k++) { d[k] = tmp % 5; tmp /= 5; }
        int cmap[5] = {0, -1, -1, -1, -1};
        int nc = 1;
        int cval = 0, p5 = 1;
        for (int k = 0; k < 6; k++) {
            int v = d[k];
            if (v > 0) {
                if (cmap[v] < 0) cmap[v] = nc++;
                v = cmap[v];
            }
            cval += v * p5;
            p5 *= 5;
        }
        if (canon6_map[cval] < 0) canon6_map[cval] = next_id6++;
        CANON6_LUT[raw] = (uint16_t)canon6_map[cval];
    }

    /* Canonicalize 4-tuples */
    int canon4_map[625];
    memset(canon4_map, -1, sizeof(canon4_map));
    int next_id4 = 0;
    for (int raw = 0; raw < 625; raw++) {
        int d[4];
        int tmp = raw;
        for (int k = 0; k < 4; k++) { d[k] = tmp % 5; tmp /= 5; }
        int cmap[5] = {0, -1, -1, -1, -1};
        int nc = 1;
        int cval = 0, p5 = 1;
        for (int k = 0; k < 4; k++) {
            int v = d[k];
            if (v > 0) {
                if (cmap[v] < 0) cmap[v] = nc++;
                v = cmap[v];
            }
            cval += v * p5;
            p5 *= 5;
        }
        if (canon4_map[cval] < 0) canon4_map[cval] = next_id4++;
        CANON4_LUT[raw] = (uint16_t)canon4_map[cval];
    }

    static const int BASE6[NUM_TUPLE6][6][2] = {
        {{0,0},{1,0},{2,0},{3,0},{4,0},{5,0}}, /* outer line */
        {{0,1},{1,1},{2,1},{3,1},{4,1},{5,1}}, /* inner line */
        {{0,2},{1,2},{2,2},{3,2},{4,2},{5,2}}, /* center line */
        {{0,0},{1,0},{2,0},{0,1},{1,1},{2,1}}, /* corner 2x3 */
        {{1,0},{2,0},{3,0},{1,1},{2,1},{3,1}}, /* edge-mid 2x3 */
        {{0,1},{1,1},{2,1},{0,2},{1,2},{2,2}}, /* inner-edge 2x3 */
        {{1,1},{2,1},{3,1},{1,2},{2,2},{3,2}}, /* core 2x3 */
        {{0,0},{1,0},{2,0},{0,1},{0,2},{1,1}}, /* corner L+1 */
        {{1,1},{2,1},{3,1},{2,0},{2,2},{2,3}}, /* inner T-junction */
    };
    static const int BASE4[NUM_TUPLE4][4][2] = {
        {{0,0},{1,0},{0,1},{1,1}}, /* corner 2x2 */
        {{1,0},{2,0},{1,1},{2,1}}, /* edge 2x2 */
        {{1,1},{2,1},{1,2},{2,2}}, /* center 2x2 */
    };

    for (int t = 0; t < NUM_TUPLE6; t++) {
        TUPLE6_OFFSET[t] = t * CANON6_STATES;
        for (int s = 0; s < NUM_SYMS; s++) {
            for (int k = 0; k < 6; k++) {
                TUPLE6_CELLS[t][s][k] = sym_transform(BASE6[t][k][0], BASE6[t][k][1], s);
            }
        }
    }
    for (int t = 0; t < NUM_TUPLE4; t++) {
        TUPLE4_OFFSET[t] = NUM_TUPLE6 * CANON6_STATES + t * CANON4_STATES;
        for (int s = 0; s < NUM_SYMS; s++) {
            for (int k = 0; k < 4; k++) {
                TUPLE4_CELLS[t][s][k] = sym_transform(BASE4[t][k][0], BASE4[t][k][1], s);
            }
        }
    }
    TABLES_INITIALIZED = 1;
}

static inline void get_ntuple_indices(const uint8_t *b, int *out_idx) {
    int p = 0;
    for (int t = 0; t < NUM_TUPLE6; t++) {
        int off = TUPLE6_OFFSET[t];
        for (int s = 0; s < NUM_SYMS; s++) {
            const int *c = TUPLE6_CELLS[t][s];
            int raw = b[c[0]] + 5 * (b[c[1]] + 5 * (b[c[2]] + 5 * (b[c[3]] + 5 * (b[c[4]] + 5 * b[c[5]]))));
            out_idx[p++] = off + CANON6_LUT[raw];
        }
    }
    for (int t = 0; t < NUM_TUPLE4; t++) {
        int off = TUPLE4_OFFSET[t];
        for (int s = 0; s < NUM_SYMS; s++) {
            const int *c = TUPLE4_CELLS[t][s];
            int raw = b[c[0]] + 5 * (b[c[1]] + 5 * (b[c[2]] + 5 * b[c[3]]));
            out_idx[p++] = off + CANON4_LUT[raw];
        }
    }
}

static inline double eval_ntuple(const uint8_t *b, const double *weights) {
    int idxs[NUM_LOOKUPS];
    get_ntuple_indices(b, idxs);
    double sum = 0.0;
    for (int i = 0; i < NUM_LOOKUPS; i++) {
        sum += weights[idxs[i]];
    }
    return sum;
}

double eval_ntuple_pub(const uint8_t *b, const double *weights) {
    return eval_ntuple(b, weights);
}

/* External feature extractor from engine.c */
extern void extract_features(const uint8_t *b, int cleared, double *f);

typedef struct {
    double *weights;
    double *tc_E;
    double *tc_A;
    int n_episodes;
    int thread_id;
    uint64_t seed_base;
    double gamma;
    double alpha;
    int use_tc;
    int target_cap;
} TDWorkerArgs;

static void *td_worker(void *arg) {
    TDWorkerArgs *a = (TDWorkerArgs *)arg;
    GameState gs;
    SplitMix64 rng;
    uint8_t tmp[NUM_CELLS];
    uint8_t best_after[NUM_CELLS];
    int moves[NUM_CELLS];
    int prev_idxs[NUM_LOOKUPS];
    int has_prev = 0;
    double prev_val = 0.0;

    for (int ep = 0; ep < a->n_episodes; ep++) {
        init_game(&gs, &rng, a->seed_base + (uint64_t)ep, 0, a->target_cap);
        has_prev = 0;

        while (!gs.done) {
            int n = get_legal_moves(gs.board, gs.is_h, moves);
            int best_m = moves[0];
            int best_cl = 0;
            double best_q = -1e18;
            double best_v = 0.0;

            for (int i = 0; i < n; i++) {
                memcpy(tmp, gs.board, NUM_CELLS);
                int cl = apply_place_and_clear(tmp, moves[i], gs.c1, gs.c2, gs.is_h);
                int vh = count_legal_moves(tmp, 1);
                int vv = count_legal_moves(tmp, 0);
                double v = (vh + vv == 0) ? 0.0 : eval_ntuple(tmp, a->weights);
                double q = (double)cl + a->gamma * v;
                if (q > best_q) {
                    best_q = q;
                    best_v = v;
                    best_m = moves[i];
                    best_cl = cl;
                    memcpy(best_after, tmp, NUM_CELLS);
                }
            }

            if (has_prev) {
                double td_err = ((double)best_cl + a->gamma * best_v) - prev_val;
                double step = td_err / (double)NUM_LOOKUPS;
                if (a->use_tc) {
                    for (int k = 0; k < NUM_LOOKUPS; k++) {
                        int wi = prev_idxs[k];
                        double abs_e = fabs(a->tc_E[wi]);
                        double a_val = a->tc_A[wi];
                        double beta = (a_val > 1e-9) ? (abs_e / a_val) : 1.0;
                        a->weights[wi] += a->alpha * beta * step;
                        a->tc_E[wi] += step;
                        a->tc_A[wi] += fabs(step);
                    }
                } else {
                    for (int k = 0; k < NUM_LOOKUPS; k++) {
                        a->weights[prev_idxs[k]] += a->alpha * step;
                    }
                }
            }

            get_ntuple_indices(best_after, prev_idxs);
            prev_val = best_v;
            has_prev = 1;

            step_game(&gs, &rng, best_m);
        }

        /* Terminal update: if lost (won == 0), true future value after last afterstate is 0 */
        if (has_prev && !gs.won) {
            double td_err = 0.0 - prev_val;
            double step = td_err / (double)NUM_LOOKUPS;
            if (a->use_tc) {
                for (int k = 0; k < NUM_LOOKUPS; k++) {
                    int wi = prev_idxs[k];
                    double abs_e = fabs(a->tc_E[wi]);
                    double a_val = a->tc_A[wi];
                    double beta = (a_val > 1e-9) ? (abs_e / a_val) : 1.0;
                    a->weights[wi] += a->alpha * beta * step;
                    a->tc_E[wi] += step;
                    a->tc_A[wi] += fabs(step);
                }
            } else {
                for (int k = 0; k < NUM_LOOKUPS; k++) {
                    a->weights[prev_idxs[k]] += a->alpha * step;
                }
            }
        }
    }
    return NULL;
}

void ntuple_train(
    double *weights,
    double *tc_E,
    double *tc_A,
    int total_episodes,
    int n_threads,
    uint64_t seed_base,
    double gamma,
    double alpha,
    int use_tc,
    int target_cap
) {
    ntuple_init_tables();
    if (n_threads <= 1) {
        TDWorkerArgs args = {weights, tc_E, tc_A, total_episodes, 0, seed_base, gamma, alpha, use_tc, target_cap};
        td_worker(&args);
        return;
    }
    if (n_threads > 16) n_threads = 16;
    pthread_t threads[16];
    TDWorkerArgs args[16];
    int chunk = total_episodes / n_threads;
    int rem = total_episodes % n_threads;
    uint64_t s = seed_base;
    for (int t = 0; t < n_threads; t++) {
        int eps = chunk + (t < rem ? 1 : 0);
        args[t] = (TDWorkerArgs){weights, tc_E, tc_A, eps, t, s, gamma, alpha, use_tc, target_cap};
        s += (uint64_t)eps;
        pthread_create(&threads[t], NULL, td_worker, &args[t]);
    }
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
    }
}

typedef struct {
    int use_2ply;
    int mode;
    int target;
    double gamma;
    double nt_scale;
    double cem_scale;
    const double *nt_weights;
    const double *cem_weights;
    const uint64_t *seeds;
    int start_idx;
    int end_idx;
    int32_t *out_cleared;
    int32_t *out_moves;
    uint8_t *out_won;
} EvalWorkerArgs;

static inline double eval_afterstate_hybrid(
    const uint8_t *b,
    int cl,
    int rem_after,
    double gamma,
    double nt_scale,
    double cem_scale,
    const double *nt_w,
    const double *cem_w
) {
    if (rem_after <= 0) return 1e9;
    int vh = count_legal_moves(b, 1);
    int vv = count_legal_moves(b, 0);
    if (vh + vv == 0) return (nt_scale * (double)cl) - 1e9;

    double val = 0.0;
    if (nt_scale != 0.0) {
        val += nt_scale * ((double)cl + gamma * eval_ntuple(b, nt_w));
    }
    if (cem_scale != 0.0) {
        double f[NUM_FEATURES];
        extract_features(b, cl, f);
        double cs = 0.0;
        for (int i = 0; i < NUM_FEATURES; i++) cs += cem_w[i] * f[i];
        val += cem_scale * cs;
    }
    return val;
}

static int choose_nt_1ply(
    const GameState *gs, double gamma, double nt_scale, double cem_scale,
    const double *nt_w, const double *cem_w
) {
    int moves[NUM_CELLS];
    int n = get_legal_moves(gs->board, gs->is_h, moves);
    int best_m = moves[0];
    double best_v = -1e18;
    uint8_t tmp[NUM_CELLS];
    for (int i = 0; i < n; i++) {
        memcpy(tmp, gs->board, NUM_CELLS);
        int cl = apply_place_and_clear(tmp, moves[i], gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl;
        if (rem1 <= 0) return moves[i];
        double v = eval_afterstate_hybrid(tmp, cl, rem1, gamma, nt_scale, cem_scale, nt_w, cem_w);
        if (v > best_v) { best_v = v; best_m = moves[i]; }
    }
    return best_m;
}

static int choose_nt_2ply(
    const GameState *gs, double gamma, double nt_scale, double cem_scale,
    const double *nt_w, const double *cem_w
) {
    int moves1[NUM_CELLS];
    int n1 = get_legal_moves(gs->board, gs->is_h, moves1);
    int best_m = moves1[0];
    double best_v = -1e18;
    uint8_t b1[NUM_CELLS], b2[NUM_CELLS];
    int h_slots[NUM_CELLS], v_slots[NUM_CELLS];

    double imm_w = nt_scale + cem_scale * cem_w[0];

    for (int i = 0; i < n1; i++) {
        memcpy(b1, gs->board, NUM_CELLS);
        int cl1 = apply_place_and_clear(b1, moves1[i], gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl1;
        if (rem1 <= 0) return moves1[i];

        int nh = get_legal_moves(b1, 1, h_slots);
        int nv = get_legal_moves(b1, 0, v_slots);
        if (nh == 0 && nv == 0) {
            double v = (double)cl1 - 1e9;
            if (v > best_v) { best_v = v; best_m = moves1[i]; }
            continue;
        }

        double total_ev = 0.0;
        double weight_h = (nh > 0) ? ((nv > 0) ? 1.0 : 2.0) : 0.0;
        double weight_v = (nv > 0) ? ((nh > 0) ? 1.0 : 2.0) : 0.0;

        if (nh > 0) {
            for (uint8_t pc1 = 1; pc1 <= 4; pc1++) {
                for (uint8_t pc2 = 1; pc2 <= 4; pc2++) {
                    double pbest = -1e18;
                    for (int j = 0; j < nh; j++) {
                        memcpy(b2, b1, NUM_CELLS);
                        int cl2 = apply_place_and_clear(b2, h_slots[j], pc1, pc2, 1);
                        double v2 = eval_afterstate_hybrid(b2, cl2, rem1 - cl2, gamma, nt_scale, cem_scale, nt_w, cem_w);
                        if (v2 > pbest) pbest = v2;
                    }
                    total_ev += weight_h * pbest;
                }
            }
        }
        if (nv > 0) {
            for (uint8_t pc1 = 1; pc1 <= 4; pc1++) {
                for (uint8_t pc2 = 1; pc2 <= 4; pc2++) {
                    double pbest = -1e18;
                    for (int j = 0; j < nv; j++) {
                        memcpy(b2, b1, NUM_CELLS);
                        int cl2 = apply_place_and_clear(b2, v_slots[j], pc1, pc2, 0);
                        double v2 = eval_afterstate_hybrid(b2, cl2, rem1 - cl2, gamma, nt_scale, cem_scale, nt_w, cem_w);
                        if (v2 > pbest) pbest = v2;
                    }
                    total_ev += weight_v * pbest;
                }
            }
        }

        double val = imm_w * (double)cl1 + gamma * (total_ev / 32.0);
        if (val > best_v) { best_v = val; best_m = moves1[i]; }
    }
    return best_m;
}

static void *eval_worker(void *arg) {
    EvalWorkerArgs *a = (EvalWorkerArgs *)arg;
    GameState gs;
    SplitMix64 rng;
    for (int idx = a->start_idx; idx < a->end_idx; idx++) {
        init_game(&gs, &rng, a->seeds[idx], a->mode, a->target);
        while (!gs.done) {
            int move = a->use_2ply
                ? choose_nt_2ply(&gs, a->gamma, a->nt_scale, a->cem_scale, a->nt_weights, a->cem_weights)
                : choose_nt_1ply(&gs, a->gamma, a->nt_scale, a->cem_scale, a->nt_weights, a->cem_weights);
            step_game(&gs, &rng, move);
        }
        a->out_cleared[idx] = gs.cleared_total;
        a->out_moves[idx] = gs.moves;
        a->out_won[idx] = gs.won;
    }
    return NULL;
}

void ntuple_eval_batch(
    int use_2ply,
    int mode,
    int target,
    double gamma,
    double nt_scale,
    double cem_scale,
    const double *nt_weights,
    const double *cem_weights,
    const uint64_t *seeds,
    int n_games,
    int n_threads,
    int32_t *out_cleared,
    int32_t *out_moves,
    uint8_t *out_won
) {
    ntuple_init_tables();
    if (n_threads <= 1 || n_games < n_threads) {
        EvalWorkerArgs args = {
            use_2ply, mode, target, gamma, nt_scale, cem_scale,
            nt_weights, cem_weights, seeds, 0, n_games, out_cleared, out_moves, out_won
        };
        eval_worker(&args);
        return;
    }
    if (n_threads > 32) n_threads = 32;
    pthread_t threads[32];
    EvalWorkerArgs args[32];
    int chunk = n_games / n_threads;
    int rem = n_games % n_threads;
    int cur = 0;
    for (int t = 0; t < n_threads; t++) {
        int len = chunk + (t < rem ? 1 : 0);
        args[t] = (EvalWorkerArgs){
            use_2ply, mode, target, gamma, nt_scale, cem_scale,
            nt_weights, cem_weights, seeds, cur, cur + len, out_cleared, out_moves, out_won
        };
        cur += len;
        pthread_create(&threads[t], NULL, eval_worker, &args[t]);
    }
    for (int t = 0; t < n_threads; t++) pthread_join(threads[t], NULL);
}

int ntuple_num_weights(void) {
    return TOTAL_NTUPLE_WEIGHTS;
}
