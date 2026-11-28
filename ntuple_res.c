#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GRID_SIZE 6
#define NUM_CELLS 36
#define NUM_TUPLE7 6
#define NUM_TUPLE6 3
#define NUM_TUPLE4 3
#define NUM_SYMS 8
#define CANON7_STATES 5200
#define CANON6_STATES 1126
#define CANON4_STATES 52
#define TOTAL_RES_WEIGHTS (NUM_TUPLE7 * CANON7_STATES + NUM_TUPLE6 * CANON6_STATES + NUM_TUPLE4 * CANON4_STATES)
#define NUM_RES_LOOKUPS ((NUM_TUPLE7 + NUM_TUPLE6 + NUM_TUPLE4) * NUM_SYMS)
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

extern void engine_init_game(GameState *gs, SplitMix64 *rng, uint64_t seed, int mode, int target);
extern int engine_step(GameState *gs, SplitMix64 *rng, int idx);
extern double eval_linear_board_pub(const uint8_t *b, int cleared, int rem_after, const double *w);
extern double eval_structural_pub(const uint8_t *b, const double *w, int *out_empty_deg, int *out_valid_h, int *out_valid_v, int *out_total_slots);
extern double eval_color_pub(const uint8_t *b, int cleared, const int *empty_deg, int valid_h, int valid_v, const double *w);

static inline int r_get_legal_moves(const uint8_t *b, uint8_t is_h, int *out_moves) {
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

static inline int r_count_legal_moves(const uint8_t *b, uint8_t is_h) {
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

static inline int r_apply_place_and_clear(uint8_t *b, int idx, uint8_t c1, uint8_t c2, uint8_t is_h) {
    int x1, y1, x2, y2;
    if (is_h) {
        b[idx] = c1; b[idx + 1] = c2;
        x1 = idx % GRID_SIZE; y1 = idx / GRID_SIZE;
        x2 = x1 + 1; y2 = y1;
    } else {
        b[idx - GRID_SIZE] = c2; b[idx] = c1;
        x1 = idx % GRID_SIZE; y1 = idx / GRID_SIZE;
        x2 = x1; y2 = y1 - 1;
    }
    uint64_t clear_mask = 0;
    int rows[2] = {y1, y2};
    int n_rows = (y1 == y2) ? 1 : 2;
    for (int r = 0; r < n_rows; r++) {
        int base = rows[r] * GRID_SIZE;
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
    int cols[2] = {x1, x2};
    int n_cols = (x1 == x2) ? 1 : 2;
    for (int c = 0; c < n_cols; c++) {
        int x = cols[c];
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

static uint16_t R_CANON7_LUT[78125];
static uint16_t R_CANON6_LUT[15625];
static uint16_t R_CANON4_LUT[625];
static int R_TUPLE7_CELLS[NUM_TUPLE7][NUM_SYMS][7];
static int R_TUPLE6_CELLS[NUM_TUPLE6][NUM_SYMS][6];
static int R_TUPLE4_CELLS[NUM_TUPLE4][NUM_SYMS][4];
static int R_TUPLE7_OFF[NUM_TUPLE7];
static int R_TUPLE6_OFF[NUM_TUPLE6];
static int R_TUPLE4_OFF[NUM_TUPLE4];
static int R_INIT = 0;

static inline int r_sym_transform(int x, int y, int sym) {
    int nx = x, ny = y;
    if (sym & 4) { int t = nx; nx = ny; ny = t; }
    int rot = sym & 3;
    for (int r = 0; r < rot; r++) {
        int tx = GRID_SIZE - 1 - ny;
        int ty = nx;
        nx = tx; ny = ty;
    }
    return ny * GRID_SIZE + nx;
}

static void init_canon_lut(int k, int max_raw, uint16_t *out_lut, int max_states) {
    int *cmap_id = (int *)malloc((size_t)max_raw * sizeof(int));
    for (int i = 0; i < max_raw; i++) cmap_id[i] = -1;
    int next_id = 0;
    for (int raw = 0; raw < max_raw; raw++) {
        int d[8];
        int tmp = raw;
        for (int j = 0; j < k; j++) { d[j] = tmp % 5; tmp /= 5; }
        int cmap[5] = {0, -1, -1, -1, -1};
        int nc = 1;
        int cval = 0, p5 = 1;
        for (int j = 0; j < k; j++) {
            int v = d[j];
            if (v > 0) {
                if (cmap[v] < 0) cmap[v] = nc++;
                v = cmap[v];
            }
            cval += v * p5;
            p5 *= 5;
        }
        if (cmap_id[cval] < 0) cmap_id[cval] = next_id++;
        out_lut[raw] = (uint16_t)cmap_id[cval];
    }
    if (next_id > max_states) {
        fprintf(stderr, "FATAL: canon states %d > max_states %d\n", next_id, max_states);
        abort();
    }
    free(cmap_id);
}

void res_ntuple_init_tables(void) {
    if (R_INIT) return;
    init_canon_lut(7, 78125, R_CANON7_LUT, CANON7_STATES);
    init_canon_lut(6, 15625, R_CANON6_LUT, CANON6_STATES);
    init_canon_lut(4, 625, R_CANON4_LUT, CANON4_STATES);

    static const int BASE7[NUM_TUPLE7][7][2] = {
        {{0,0},{1,0},{2,0},{0,1},{1,1},{2,1},{0,2}}, /* Corner 2x3+1 */
        {{1,0},{2,0},{3,0},{1,1},{2,1},{3,1},{2,2}}, /* Edge-mid 2x3+1 */
        {{1,1},{2,1},{3,1},{1,2},{2,2},{3,2},{2,3}}, /* Core 2x3+1 */
        {{2,1},{1,2},{2,2},{3,2},{2,3},{2,0},{0,2}}, /* Plus/cross 7-cell */
        {{0,0},{1,0},{2,0},{0,1},{1,1},{0,2},{2,2}}, /* Corner 3x3-minus-2 */
        {{0,0},{1,0},{2,0},{3,0},{4,0},{5,0},{2,1}}, /* Row-6 + neighbor */
    };
    static const int BASE6[NUM_TUPLE6][6][2] = {
        {{0,0},{1,0},{2,0},{3,0},{4,0},{5,0}},
        {{0,1},{1,1},{2,1},{3,1},{4,1},{5,1}},
        {{0,2},{1,2},{2,2},{3,2},{4,2},{5,2}},
    };
    static const int BASE4[NUM_TUPLE4][4][2] = {
        {{0,0},{1,0},{0,1},{1,1}},
        {{1,0},{2,0},{1,1},{2,1}},
        {{1,1},{2,1},{1,2},{2,2}},
    };

    int off = 0;
    for (int t = 0; t < NUM_TUPLE7; t++) {
        R_TUPLE7_OFF[t] = off;
        off += CANON7_STATES;
        for (int s = 0; s < NUM_SYMS; s++)
            for (int k = 0; k < 7; k++)
                R_TUPLE7_CELLS[t][s][k] = r_sym_transform(BASE7[t][k][0], BASE7[t][k][1], s);
    }
    for (int t = 0; t < NUM_TUPLE6; t++) {
        R_TUPLE6_OFF[t] = off;
        off += CANON6_STATES;
        for (int s = 0; s < NUM_SYMS; s++)
            for (int k = 0; k < 6; k++)
                R_TUPLE6_CELLS[t][s][k] = r_sym_transform(BASE6[t][k][0], BASE6[t][k][1], s);
    }
    for (int t = 0; t < NUM_TUPLE4; t++) {
        R_TUPLE4_OFF[t] = off;
        off += CANON4_STATES;
        for (int s = 0; s < NUM_SYMS; s++)
            for (int k = 0; k < 4; k++)
                R_TUPLE4_CELLS[t][s][k] = r_sym_transform(BASE4[t][k][0], BASE4[t][k][1], s);
    }
    R_INIT = 1;
}

static inline void get_res_indices(const uint8_t *b, int *out_idx) {
    int p = 0;
    for (int t = 0; t < NUM_TUPLE7; t++) {
        int off = R_TUPLE7_OFF[t];
        for (int s = 0; s < NUM_SYMS; s++) {
            const int *c = R_TUPLE7_CELLS[t][s];
            int raw = b[c[0]] + 5 * (b[c[1]] + 5 * (b[c[2]] + 5 * (b[c[3]] + 5 * (b[c[4]] + 5 * (b[c[5]] + 5 * b[c[6]])))));
            out_idx[p++] = off + R_CANON7_LUT[raw];
        }
    }
    for (int t = 0; t < NUM_TUPLE6; t++) {
        int off = R_TUPLE6_OFF[t];
        for (int s = 0; s < NUM_SYMS; s++) {
            const int *c = R_TUPLE6_CELLS[t][s];
            int raw = b[c[0]] + 5 * (b[c[1]] + 5 * (b[c[2]] + 5 * (b[c[3]] + 5 * (b[c[4]] + 5 * b[c[5]]))));
            out_idx[p++] = off + R_CANON6_LUT[raw];
        }
    }
    for (int t = 0; t < NUM_TUPLE4; t++) {
        int off = R_TUPLE4_OFF[t];
        for (int s = 0; s < NUM_SYMS; s++) {
            const int *c = R_TUPLE4_CELLS[t][s];
            int raw = b[c[0]] + 5 * (b[c[1]] + 5 * (b[c[2]] + 5 * b[c[3]]));
            out_idx[p++] = off + R_CANON4_LUT[raw];
        }
    }
}

static inline double eval_res_ntuple(const uint8_t *b, const double *weights) {
    int idxs[NUM_RES_LOOKUPS];
    get_res_indices(b, idxs);
    double sum = 0.0;
    for (int i = 0; i < NUM_RES_LOOKUPS; i++) sum += weights[idxs[i]];
    return sum;
}

double eval_res_ntuple_pub(const uint8_t *b, const double *weights) {
    return eval_res_ntuple(b, weights);
}

int res_ntuple_num_weights(void) {
    return TOTAL_RES_WEIGHTS;
}

typedef struct {
    double *nt_w;
    double *tc_E;
    double *tc_A;
    const double *cem_w;
    double cem_base_scale;
    int n_episodes;
    uint64_t seed_base;
    double gamma;
    double alpha;
    int target_cap;
} ResTDArgs;

static void *res_td_worker(void *arg) {
    ResTDArgs *a = (ResTDArgs *)arg;
    GameState gs;
    SplitMix64 rng;
    uint8_t tmp[NUM_CELLS], best_after[NUM_CELLS];
    int moves[NUM_CELLS];
    int prev_idxs[NUM_RES_LOOKUPS];
    int has_prev = 0;
    double prev_vtotal = 0.0;

    for (int ep = 0; ep < a->n_episodes; ep++) {
        engine_init_game(&gs, &rng, a->seed_base + (uint64_t)ep, 0, a->target_cap);
        has_prev = 0;

        while (!gs.done) {
            int n = r_get_legal_moves(gs.board, gs.is_h, moves);
            int best_m = moves[0];
            int best_cl = 0;
            double best_q = -1e18;
            double best_vtotal = 0.0;

            for (int i = 0; i < n; i++) {
                memcpy(tmp, gs.board, NUM_CELLS);
                int cl = r_apply_place_and_clear(tmp, moves[i], gs.c1, gs.c2, gs.is_h);
                int vh = r_count_legal_moves(tmp, 1);
                int vv = r_count_legal_moves(tmp, 0);
                double v_tot = 0.0;
                double q;
                if (gs.remaining - cl <= 0) {
                    v_tot = 0.0;
                    q = 1e9;
                } else if (vh + vv == 0) {
                    v_tot = 0.0;
                    q = (double)cl - 1e9;
                } else {
                    v_tot = a->cem_base_scale * eval_linear_board_pub(tmp, 0, gs.remaining - cl, a->cem_w)
                          + eval_res_ntuple(tmp, a->nt_w);
                    q = (double)cl + a->gamma * v_tot;
                }
                if (q > best_q) {
                    best_q = q;
                    best_vtotal = v_tot;
                    best_m = moves[i];
                    best_cl = cl;
                    memcpy(best_after, tmp, NUM_CELLS);
                }
            }

            if (has_prev) {
                double td_err = ((double)best_cl + a->gamma * best_vtotal) - prev_vtotal;
                double step = td_err / (double)NUM_RES_LOOKUPS;
                for (int k = 0; k < NUM_RES_LOOKUPS; k++) {
                    int wi = prev_idxs[k];
                    double a_val = a->tc_A[wi];
                    double beta = (a_val > 1e-9) ? (fabs(a->tc_E[wi]) / a_val) : 1.0;
                    a->nt_w[wi] += a->alpha * beta * step;
                    a->tc_E[wi] += step;
                    a->tc_A[wi] += fabs(step);
                }
            }

            get_res_indices(best_after, prev_idxs);
            prev_vtotal = best_vtotal;
            has_prev = 1;

            engine_step(&gs, &rng, best_m);
        }

        if (has_prev && !gs.won) {
            double td_err = 0.0 - prev_vtotal;
            double step = td_err / (double)NUM_RES_LOOKUPS;
            for (int k = 0; k < NUM_RES_LOOKUPS; k++) {
                int wi = prev_idxs[k];
                double a_val = a->tc_A[wi];
                double beta = (a_val > 1e-9) ? (fabs(a->tc_E[wi]) / a_val) : 1.0;
                a->nt_w[wi] += a->alpha * beta * step;
                a->tc_E[wi] += step;
                a->tc_A[wi] += fabs(step);
            }
        }
    }
    return NULL;
}

void res_ntuple_train(
    double *nt_w, double *tc_E, double *tc_A, const double *cem_w, double cem_base_scale,
    int total_episodes, int n_threads, uint64_t seed_base, double gamma, double alpha, int target_cap
) {
    res_ntuple_init_tables();
    if (n_threads <= 1) {
        ResTDArgs args = {nt_w, tc_E, tc_A, cem_w, cem_base_scale, total_episodes, seed_base, gamma, alpha, target_cap};
        res_td_worker(&args);
        return;
    }
    if (n_threads > 16) n_threads = 16;
    pthread_t threads[16];
    ResTDArgs args[16];
    int chunk = total_episodes / n_threads;
    int rem = total_episodes % n_threads;
    uint64_t s = seed_base;
    for (int t = 0; t < n_threads; t++) {
        int eps = chunk + (t < rem ? 1 : 0);
        args[t] = (ResTDArgs){nt_w, tc_E, tc_A, cem_w, cem_base_scale, eps, s, gamma, alpha, target_cap};
        s += (uint64_t)eps;
        pthread_create(&threads[t], NULL, res_td_worker, &args[t]);
    }
    for (int t = 0; t < n_threads; t++) pthread_join(threads[t], NULL);
}

static int choose_res_1ply(
    const GameState *gs, double gamma, double cem_base_scale,
    const double *nt_w, const double *cem_w
) {
    int moves[NUM_CELLS];
    int n = r_get_legal_moves(gs->board, gs->is_h, moves);
    int best_m = moves[0];
    double best_q = -1e18;
    uint8_t tmp[NUM_CELLS];
    for (int i = 0; i < n; i++) {
        memcpy(tmp, gs->board, NUM_CELLS);
        int cl = r_apply_place_and_clear(tmp, moves[i], gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl;
        if (rem1 <= 0) return moves[i];
        int vh = r_count_legal_moves(tmp, 1);
        int vv = r_count_legal_moves(tmp, 0);
        double q;
        if (vh + vv == 0) {
            q = (double)cl - 1e9;
        } else {
            double v = cem_base_scale * eval_linear_board_pub(tmp, 0, rem1, cem_w) + eval_res_ntuple(tmp, nt_w);
            q = (double)cl + gamma * v;
        }
        if (q > best_q) { best_q = q; best_m = moves[i]; }
    }
    return best_m;
}

static int choose_res_2ply(
    const GameState *gs, double gamma, double cem_base_scale,
    const double *nt_w, const double *cem_w
) {
    int moves1[NUM_CELLS];
    int n1 = r_get_legal_moves(gs->board, gs->is_h, moves1);
    int best_m = moves1[0];
    double best_val = -1e18;
    uint8_t b1[NUM_CELLS], b2[NUM_CELLS];
    int h_slots[NUM_CELLS], v_slots[NUM_CELLS];

    double h_struct[NUM_CELLS], v_struct[NUM_CELLS];
    int h_vh[NUM_CELLS], h_vv[NUM_CELLS], h_ts[NUM_CELLS];
    int v_vh[NUM_CELLS], v_vv[NUM_CELLS], v_ts[NUM_CELLS];
    int h_deg[NUM_CELLS][NUM_CELLS], v_deg[NUM_CELLS][NUM_CELLS];

    for (int i = 0; i < n1; i++) {
        int m1 = moves1[i];
        memcpy(b1, gs->board, NUM_CELLS);
        int cl1 = r_apply_place_and_clear(b1, m1, gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl1;
        if (rem1 <= 0) return m1;

        int nh = r_get_legal_moves(b1, 1, h_slots);
        int nv = r_get_legal_moves(b1, 0, v_slots);
        if (nh == 0 && nv == 0) {
            double v = (double)cl1 - 1e9;
            if (v > best_val) { best_val = v; best_m = m1; }
            continue;
        }

        for (int j = 0; j < nh; j++) {
            memcpy(b2, b1, NUM_CELLS);
            b2[h_slots[j]] = 1; b2[h_slots[j] + 1] = 1;
            h_struct[j] = eval_structural_pub(b2, cem_w, h_deg[j], &h_vh[j], &h_vv[j], &h_ts[j]);
        }
        for (int j = 0; j < nv; j++) {
            memcpy(b2, b1, NUM_CELLS);
            b2[v_slots[j]] = 1; b2[v_slots[j] - GRID_SIZE] = 1;
            v_struct[j] = eval_structural_pub(b2, cem_w, v_deg[j], &v_vh[j], &v_vv[j], &v_ts[j]);
        }

        double total_ev = 0.0;
        double wh = (nh > 0) ? ((nv > 0) ? 1.0 : 2.0) : 0.0;
        double wv = (nv > 0) ? ((nh > 0) ? 1.0 : 2.0) : 0.0;

        if (nh > 0) {
            for (uint8_t pc1 = 1; pc1 <= 4; pc1++) {
                for (uint8_t pc2 = 1; pc2 <= 4; pc2++) {
                    double pbest = -1e18;
                    for (int j = 0; j < nh; j++) {
                        memcpy(b2, b1, NUM_CELLS);
                        int cl2 = r_apply_place_and_clear(b2, h_slots[j], pc1, pc2, 1);
                        int rem2 = rem1 - cl2;
                        double v2;
                        if (rem2 <= 0) {
                            v2 = 1e9;
                        } else if (cl2 == 0) {
                            if (h_ts[j] == 0) v2 = -1e9;
                            else {
                                double cs = h_struct[j] + eval_color_pub(b2, 0, h_deg[j], h_vh[j], h_vv[j], cem_w);
                                double v = cem_base_scale * cs + eval_res_ntuple(b2, nt_w);
                                v2 = gamma * v;
                            }
                        } else {
                            int vh2 = r_count_legal_moves(b2, 1);
                            int vv2 = r_count_legal_moves(b2, 0);
                            if (vh2 + vv2 == 0) v2 = (double)cl2 - 1e9;
                            else {
                                double v = cem_base_scale * eval_linear_board_pub(b2, 0, rem2, cem_w) + eval_res_ntuple(b2, nt_w);
                                v2 = (double)cl2 + gamma * v;
                            }
                        }
                        if (v2 > pbest) pbest = v2;
                    }
                    total_ev += wh * pbest;
                }
            }
        }
        if (nv > 0) {
            for (uint8_t pc1 = 1; pc1 <= 4; pc1++) {
                for (uint8_t pc2 = 1; pc2 <= 4; pc2++) {
                    double pbest = -1e18;
                    for (int j = 0; j < nv; j++) {
                        memcpy(b2, b1, NUM_CELLS);
                        int cl2 = r_apply_place_and_clear(b2, v_slots[j], pc1, pc2, 0);
                        int rem2 = rem1 - cl2;
                        double v2;
                        if (rem2 <= 0) {
                            v2 = 1e9;
                        } else if (cl2 == 0) {
                            if (v_ts[j] == 0) v2 = -1e9;
                            else {
                                double cs = v_struct[j] + eval_color_pub(b2, 0, v_deg[j], v_vh[j], v_vv[j], cem_w);
                                double v = cem_base_scale * cs + eval_res_ntuple(b2, nt_w);
                                v2 = gamma * v;
                            }
                        } else {
                            int vh2 = r_count_legal_moves(b2, 1);
                            int vv2 = r_count_legal_moves(b2, 0);
                            if (vh2 + vv2 == 0) v2 = (double)cl2 - 1e9;
                            else {
                                double v = cem_base_scale * eval_linear_board_pub(b2, 0, rem2, cem_w) + eval_res_ntuple(b2, nt_w);
                                v2 = (double)cl2 + gamma * v;
                            }
                        }
                        if (v2 > pbest) pbest = v2;
                    }
                    total_ev += wv * pbest;
                }
            }
        }
        double val = (double)cl1 + gamma * (total_ev / 32.0);
        if (val > best_val) { best_val = val; best_m = m1; }
    }
    return best_m;
}

typedef struct {
    int use_2ply;
    int mode;
    int target;
    double gamma;
    double cem_base_scale;
    const double *nt_w;
    const double *cem_w;
    const uint64_t *seeds;
    int start_idx;
    int end_idx;
    int32_t *out_cleared;
    int32_t *out_moves;
    uint8_t *out_won;
} ResEvalArgs;

static void *res_eval_worker(void *arg) {
    ResEvalArgs *a = (ResEvalArgs *)arg;
    GameState gs;
    SplitMix64 rng;
    for (int idx = a->start_idx; idx < a->end_idx; idx++) {
        engine_init_game(&gs, &rng, a->seeds[idx], a->mode, a->target);
        while (!gs.done) {
            int mv = a->use_2ply
                ? choose_res_2ply(&gs, a->gamma, a->cem_base_scale, a->nt_w, a->cem_w)
                : choose_res_1ply(&gs, a->gamma, a->cem_base_scale, a->nt_w, a->cem_w);
            engine_step(&gs, &rng, mv);
        }
        a->out_cleared[idx] = gs.cleared_total;
        a->out_moves[idx] = gs.moves;
        a->out_won[idx] = gs.won;
    }
    return NULL;
}

void res_ntuple_eval_batch(
    int use_2ply, int mode, int target, double gamma, double cem_base_scale,
    const double *nt_w, const double *cem_w, const uint64_t *seeds,
    int n_games, int n_threads, int32_t *out_cleared, int32_t *out_moves, uint8_t *out_won
) {
    res_ntuple_init_tables();
    if (n_threads <= 1 || n_games < n_threads) {
        ResEvalArgs args = {use_2ply, mode, target, gamma, cem_base_scale, nt_w, cem_w, seeds, 0, n_games, out_cleared, out_moves, out_won};
        res_eval_worker(&args);
        return;
    }
    if (n_threads > 32) n_threads = 32;
    pthread_t threads[32];
    ResEvalArgs args[32];
    int chunk = n_games / n_threads;
    int rem = n_games % n_threads;
    int cur = 0;
    for (int t = 0; t < n_threads; t++) {
        int len = chunk + (t < rem ? 1 : 0);
        args[t] = (ResEvalArgs){use_2ply, mode, target, gamma, cem_base_scale, nt_w, cem_w, seeds, cur, cur + len, out_cleared, out_moves, out_won};
        cur += len;
        pthread_create(&threads[t], NULL, res_eval_worker, &args[t]);
    }
    for (int t = 0; t < n_threads; t++) pthread_join(threads[t], NULL);
}
