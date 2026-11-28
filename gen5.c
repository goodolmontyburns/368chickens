#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GRID_SIZE 6
#define NUM_CELLS 36
#define NUM_FEATURES 26

#define G5_HYBRID_1PLY 0
#define G5_HYBRID_2PLY 1
#define G5_ADAPTIVE_3PLY 2
#define G5_CRISIS_ROLLOUT 3
#define G5_COMBINED 4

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
extern void ntuple_init_tables(void);
extern double eval_ntuple_pub(const uint8_t *b, const double *weights);

static inline int g5_get_legal_moves(const uint8_t *b, uint8_t is_h, int *out_moves) {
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

static inline int g5_count_legal_moves(const uint8_t *b, uint8_t is_h) {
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

static inline int g5_apply_place_and_clear(uint8_t *b, int idx, uint8_t c1, uint8_t c2, uint8_t is_h) {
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

static inline void count_board_stats(const uint8_t *b, int *out_empty, int *out_total_slots) {
    int empty = 0, vh = 0, vv = 0;
    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE; x++) {
            int i = base + x;
            if (b[i] == 0) {
                empty++;
                if (x < GRID_SIZE - 1 && b[i + 1] == 0) vh++;
                if (y > 0 && b[i - GRID_SIZE] == 0) vv++;
            }
        }
    }
    *out_empty = empty;
    *out_total_slots = vh + vv;
}

static inline double eval_hybrid_full(
    const uint8_t *b, int cl, int rem_after, double gamma,
    double nt_scale, double cem_scale, const double *nt_w, const double *cem_w
) {
    if (rem_after <= 0) return 1e9;
    int vh = g5_count_legal_moves(b, 1);
    int vv = g5_count_legal_moves(b, 0);
    if (vh + vv == 0) return (nt_scale * (double)cl) - 1e9;

    double val = 0.0;
    if (nt_scale != 0.0) {
        val += nt_scale * ((double)cl + gamma * eval_ntuple_pub(b, nt_w));
    }
    if (cem_scale != 0.0) {
        val += cem_scale * eval_linear_board_pub(b, cl, rem_after, cem_w);
    }
    return val;
}

static int choose_hybrid_1ply(
    const GameState *gs, double gamma, double nt_scale, double cem_scale,
    const double *nt_w, const double *cem_w
) {
    int moves[NUM_CELLS];
    int n = g5_get_legal_moves(gs->board, gs->is_h, moves);
    int best_m = moves[0];
    double best_v = -1e18;
    uint8_t tmp[NUM_CELLS];
    for (int i = 0; i < n; i++) {
        memcpy(tmp, gs->board, NUM_CELLS);
        int cl = g5_apply_place_and_clear(tmp, moves[i], gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl;
        if (rem1 <= 0) return moves[i];
        double v = eval_hybrid_full(tmp, cl, rem1, gamma, nt_scale, cem_scale, nt_w, cem_w);
        if (v > best_v) { best_v = v; best_m = moves[i]; }
    }
    return best_m;
}

/* Fast cached Hybrid 2-Ply Expectimax returning sorted root move scores */
static int score_hybrid_2ply_all(
    const GameState *gs, double gamma, double nt_scale, double cem_scale,
    const double *nt_w, const double *cem_w,
    int *out_moves, double *out_scores
) {
    int moves1[NUM_CELLS];
    int n1 = g5_get_legal_moves(gs->board, gs->is_h, moves1);
    uint8_t b1[NUM_CELLS], b2[NUM_CELLS];
    int h_slots[NUM_CELLS], v_slots[NUM_CELLS];

    double h_struct[NUM_CELLS], v_struct[NUM_CELLS];
    int h_vh[NUM_CELLS], h_vv[NUM_CELLS], h_ts[NUM_CELLS];
    int v_vh[NUM_CELLS], v_vv[NUM_CELLS], v_ts[NUM_CELLS];
    int h_deg[NUM_CELLS][NUM_CELLS], v_deg[NUM_CELLS][NUM_CELLS];

    double imm_w = nt_scale + cem_scale * cem_w[0];

    for (int i = 0; i < n1; i++) {
        int m1 = moves1[i];
        out_moves[i] = m1;
        memcpy(b1, gs->board, NUM_CELLS);
        int cl1 = g5_apply_place_and_clear(b1, m1, gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl1;
        if (rem1 <= 0) {
            out_scores[i] = 1e12;
            continue;
        }

        int nh = g5_get_legal_moves(b1, 1, h_slots);
        int nv = g5_get_legal_moves(b1, 0, v_slots);
        if (nh == 0 && nv == 0) {
            out_scores[i] = (double)cl1 - 1e9;
            continue;
        }

        if (cem_scale != 0.0) {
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
                        int cl2 = g5_apply_place_and_clear(b2, h_slots[j], pc1, pc2, 1);
                        int rem2 = rem1 - cl2;
                        double v2;
                        if (rem2 <= 0) {
                            v2 = 1e9;
                        } else if (cl2 == 0 && cem_scale != 0.0) {
                            if (h_ts[j] == 0) {
                                v2 = -1e9;
                            } else {
                                double cs = h_struct[j] + eval_color_pub(b2, 0, h_deg[j], h_vh[j], h_vv[j], cem_w);
                                double nt = (nt_scale != 0.0) ? (gamma * eval_ntuple_pub(b2, nt_w)) : 0.0;
                                v2 = nt_scale * nt + cem_scale * cs;
                            }
                        } else {
                            v2 = eval_hybrid_full(b2, cl2, rem2, gamma, nt_scale, cem_scale, nt_w, cem_w);
                        }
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
                        int cl2 = g5_apply_place_and_clear(b2, v_slots[j], pc1, pc2, 0);
                        int rem2 = rem1 - cl2;
                        double v2;
                        if (rem2 <= 0) {
                            v2 = 1e9;
                        } else if (cl2 == 0 && cem_scale != 0.0) {
                            if (v_ts[j] == 0) {
                                v2 = -1e9;
                            } else {
                                double cs = v_struct[j] + eval_color_pub(b2, 0, v_deg[j], v_vh[j], v_vv[j], cem_w);
                                double nt = (nt_scale != 0.0) ? (gamma * eval_ntuple_pub(b2, nt_w)) : 0.0;
                                v2 = nt_scale * nt + cem_scale * cs;
                            }
                        } else {
                            v2 = eval_hybrid_full(b2, cl2, rem2, gamma, nt_scale, cem_scale, nt_w, cem_w);
                        }
                        if (v2 > pbest) pbest = v2;
                    }
                    total_ev += weight_v * pbest;
                }
            }
        }
        out_scores[i] = imm_w * (double)cl1 + gamma * (total_ev / 32.0);
    }

    /* Sort descending by score */
    for (int i = 0; i < n1 - 1; i++) {
        int mj = i;
        for (int j = i + 1; j < n1; j++) {
            if (out_scores[j] > out_scores[mj]) mj = j;
        }
        if (mj != i) {
            double ts = out_scores[i]; out_scores[i] = out_scores[mj]; out_scores[mj] = ts;
            int tm = out_moves[i]; out_moves[i] = out_moves[mj]; out_moves[mj] = tm;
        }
    }
    return n1;
}

/* Ply-3 exact 32-piece 1-step Expectimax using consistent Hybrid leaf evaluation */
static double eval_ply3_expectimax(
    const uint8_t *b2, int rem2, double gamma,
    double nt_scale, double cem_scale, const double *nt_w, const double *cem_w
) {
    if (rem2 <= 0) return 1e9;
    int h3[NUM_CELLS], v3[NUM_CELLS];
    int nh3 = g5_get_legal_moves(b2, 1, h3);
    int nv3 = g5_get_legal_moves(b2, 0, v3);
    if (nh3 == 0 && nv3 == 0) return -1e9;

    double total_ev = 0.0;
    double wh = (nh3 > 0) ? ((nv3 > 0) ? 1.0 : 2.0) : 0.0;
    double wv = (nv3 > 0) ? ((nh3 > 0) ? 1.0 : 2.0) : 0.0;
    uint8_t b3[NUM_CELLS];

    if (nh3 > 0) {
        for (uint8_t pc1 = 1; pc1 <= 4; pc1++) {
            for (uint8_t pc2 = 1; pc2 <= 4; pc2++) {
                double pbest = -1e18;
                for (int j = 0; j < nh3; j++) {
                    memcpy(b3, b2, NUM_CELLS);
                    int cl3 = g5_apply_place_and_clear(b3, h3[j], pc1, pc2, 1);
                    double v3s = eval_hybrid_full(b3, cl3, rem2 - cl3, gamma, nt_scale, cem_scale, nt_w, cem_w);
                    if (v3s > pbest) pbest = v3s;
                }
                total_ev += wh * pbest;
            }
        }
    }
    if (nv3 > 0) {
        for (uint8_t pc1 = 1; pc1 <= 4; pc1++) {
            for (uint8_t pc2 = 1; pc2 <= 4; pc2++) {
                double pbest = -1e18;
                for (int j = 0; j < nv3; j++) {
                    memcpy(b3, b2, NUM_CELLS);
                    int cl3 = g5_apply_place_and_clear(b3, v3[j], pc1, pc2, 0);
                    double v3s = eval_hybrid_full(b3, cl3, rem2 - cl3, gamma, nt_scale, cem_scale, nt_w, cem_w);
                    if (v3s > pbest) pbest = v3s;
                }
                total_ev += wv * pbest;
            }
        }
    }
    return total_ev / 32.0;
}

static int choose_adaptive_3ply(
    const GameState *gs, double gamma, double nt_scale, double cem_scale,
    const double *nt_w, const double *cem_w, int trig_slots, int k1_max, int k2_max
) {
    int moves[NUM_CELLS];
    double scores[NUM_CELLS];
    int n1 = score_hybrid_2ply_all(gs, gamma, nt_scale, cem_scale, nt_w, cem_w, moves, scores);
    if (n1 == 1 || scores[0] > 1e11) return moves[0];

    int empty_cnt, total_slots;
    count_board_stats(gs->board, &empty_cnt, &total_slots);
    if (total_slots > trig_slots) return moves[0];

    int k1 = (n1 < k1_max) ? n1 : k1_max;
    int best_m = moves[0];
    double best_v = -1e18;
    uint8_t b1[NUM_CELLS], b2[NUM_CELLS];
    int h_slots[NUM_CELLS], v_slots[NUM_CELLS];
    double imm_w = nt_scale + cem_scale * cem_w[0];

    for (int i = 0; i < k1; i++) {
        int m1 = moves[i];
        memcpy(b1, gs->board, NUM_CELLS);
        int cl1 = g5_apply_place_and_clear(b1, m1, gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl1;
        if (rem1 <= 0) return m1;

        int nh = g5_get_legal_moves(b1, 1, h_slots);
        int nv = g5_get_legal_moves(b1, 0, v_slots);
        if (nh == 0 && nv == 0) {
            double v = imm_w * (double)cl1 - 1e9;
            if (v > best_v) { best_v = v; best_m = m1; }
            continue;
        }

        double total_ev = 0.0;
        double wh = (nh > 0) ? ((nv > 0) ? 1.0 : 2.0) : 0.0;
        double wv = (nv > 0) ? ((nh > 0) ? 1.0 : 2.0) : 0.0;

        for (int ori = 0; ori < 2; ori++) {
            int nslots = (ori == 0) ? nh : nv;
            double w_ori = (ori == 0) ? wh : wv;
            const int *slots = (ori == 0) ? h_slots : v_slots;
            uint8_t is_h2 = (ori == 0) ? 1 : 0;
            if (nslots == 0) continue;

            for (uint8_t pc1 = 1; pc1 <= 4; pc1++) {
                for (uint8_t pc2 = 1; pc2 <= 4; pc2++) {
                    int top_j[4];
                    double top_s[4];
                    int top_cl[4];
                    int k2 = (nslots < k2_max) ? nslots : k2_max;
                    for (int t = 0; t < k2; t++) { top_s[t] = -1e18; top_j[t] = -1; top_cl[t] = 0; }

                    for (int j = 0; j < nslots; j++) {
                        memcpy(b2, b1, NUM_CELLS);
                        int cl2 = g5_apply_place_and_clear(b2, slots[j], pc1, pc2, is_h2);
                        double s2 = eval_hybrid_full(b2, cl2, rem1 - cl2, gamma, nt_scale, cem_scale, nt_w, cem_w);
                        if (s2 > top_s[k2 - 1]) {
                            int pos = k2 - 1;
                            while (pos > 0 && s2 > top_s[pos - 1]) {
                                top_s[pos] = top_s[pos - 1];
                                top_j[pos] = top_j[pos - 1];
                                top_cl[pos] = top_cl[pos - 1];
                                pos--;
                            }
                            top_s[pos] = s2; top_j[pos] = j; top_cl[pos] = cl2;
                        }
                    }

                    double pbest3 = -1e18;
                    for (int t = 0; t < k2; t++) {
                        int j = top_j[t];
                        int cl2 = top_cl[t];
                        if (rem1 - cl2 <= 0) {
                            pbest3 = 1e9;
                            break;
                        }
                        memcpy(b2, b1, NUM_CELLS);
                        g5_apply_place_and_clear(b2, slots[j], pc1, pc2, is_h2);
                        double v3 = imm_w * (double)cl2 + gamma * eval_ply3_expectimax(b2, rem1 - cl2, gamma, nt_scale, cem_scale, nt_w, cem_w);
                        if (v3 > pbest3) pbest3 = v3;
                    }
                    total_ev += w_ori * pbest3;
                }
            }
        }

        double val = imm_w * (double)cl1 + gamma * (total_ev / 32.0);
        if (val > best_v) { best_v = val; best_m = m1; }
    }
    return best_m;
}

static double run_crn_rollout(
    const uint8_t *b_start, int rem_start, uint64_t seed, int horizon,
    int use_hybrid_base, double gamma, double nt_scale, double cem_scale,
    const double *nt_w, const double *cem_w
) {
    GameState sim;
    memset(&sim, 0, sizeof(GameState));
    memcpy(sim.board, b_start, NUM_CELLS);
    sim.remaining = rem_start;
    if (sim.remaining <= 0) return 2.0 + 0.002 * (double)horizon;

    SplitMix64 rng = {seed};
    int cleared_rollout = 0;
    int step = 0;

    while (step < horizon) {
        uint8_t c1, c2, is_h;
        sm64_next_piece(&rng, &c1, &c2, &is_h);
        if (g5_count_legal_moves(sim.board, is_h) == 0) {
            is_h = (uint8_t)(!is_h);
            if (g5_count_legal_moves(sim.board, is_h) == 0) {
                return 0.001 * (double)cleared_rollout; /* Lost before H */
            }
        }
        sim.c1 = c1; sim.c2 = c2; sim.is_h = is_h;
        int mv = use_hybrid_base
            ? choose_hybrid_1ply(&sim, gamma, nt_scale, cem_scale, nt_w, cem_w)
            : choose_hybrid_1ply(&sim, gamma, 0.0, 1.0, nt_w, cem_w);
        int cl = g5_apply_place_and_clear(sim.board, mv, c1, c2, is_h);
        cleared_rollout += cl;
        sim.remaining -= cl;
        step++;
        if (sim.remaining <= 0) {
            return 2.0 + 0.002 * (double)(horizon - step); /* Won within H */
        }
    }

    int empty_cnt = 0;
    for (int i = 0; i < NUM_CELLS; i++) if (sim.board[i] == 0) empty_cnt++;
    return 1.0 + 0.004 * (double)cleared_rollout + 0.008 * (double)empty_cnt;
}

static int choose_crisis_rollout(
    const GameState *gs, double gamma, double nt_scale, double cem_scale,
    const double *nt_w, const double *cem_w,
    int trig_slots, int trig_empty, int trig_rem,
    int top_k, int n_rollouts, int horizon, int use_hybrid_base,
    uint64_t base_seed, int use_3ply_too
) {
    int moves[NUM_CELLS];
    double scores[NUM_CELLS];
    int n1 = score_hybrid_2ply_all(gs, gamma, nt_scale, cem_scale, nt_w, cem_w, moves, scores);
    if (n1 == 1 || scores[0] > 1e11) return moves[0];

    int empty_cnt, total_slots;
    count_board_stats(gs->board, &empty_cnt, &total_slots);

    if (use_3ply_too && total_slots <= trig_slots && gs->remaining > trig_rem) {
        return choose_adaptive_3ply(gs, gamma, nt_scale, cem_scale, nt_w, cem_w, trig_slots, 4, 2);
    }

    int in_crisis = (total_slots <= trig_slots && !use_3ply_too)
                 || (trig_empty >= 0 && empty_cnt <= trig_empty)
                 || (gs->remaining <= trig_rem);
    if (!in_crisis) return moves[0];

    int k = (n1 < top_k) ? n1 : top_k;
    int best_m = moves[0];
    double best_r = -1e18;
    uint8_t b1[NUM_CELLS];

    for (int i = 0; i < k; i++) {
        int m1 = moves[i];
        memcpy(b1, gs->board, NUM_CELLS);
        int cl1 = g5_apply_place_and_clear(b1, m1, gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl1;
        if (rem1 <= 0) return m1;

        int vh = g5_count_legal_moves(b1, 1);
        int vv = g5_count_legal_moves(b1, 0);
        if (vh + vv == 0) {
            double r = -1e9;
            if (r > best_r) { best_r = r; best_m = m1; }
            continue;
        }

        double sum_r = 0.0;
        for (int r_idx = 0; r_idx < n_rollouts; r_idx++) {
            /* Common Random Numbers across all k candidates! */
            uint64_t rseed = base_seed ^ ((uint64_t)(gs->moves + 1) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)(r_idx * 1000003ULL);
            double sc = run_crn_rollout(b1, rem1, rseed, horizon, use_hybrid_base, gamma, nt_scale, cem_scale, nt_w, cem_w);
            if (cl1 > 0) sc += 0.004 * (double)cl1;
            sum_r += sc;
        }
        double mean_r = sum_r / (double)n_rollouts;
        if (mean_r > best_r) { best_r = mean_r; best_m = m1; }
    }
    return best_m;
}

typedef struct {
    int solver_mode;
    int mode;
    int target;
    double gamma;
    double nt_scale;
    double cem_scale;
    const double *nt_weights;
    const double *cem_weights;
    int trig_slots;
    int trig_empty;
    int trig_rem;
    int top_k;
    int n_rollouts;
    int horizon;
    int use_hybrid_base;
    int use_3ply_too;
    const uint64_t *seeds;
    int start_idx;
    int end_idx;
    int32_t *out_cleared;
    int32_t *out_moves;
    uint8_t *out_won;
} G5WorkerArgs;

static void *g5_worker(void *arg) {
    G5WorkerArgs *a = (G5WorkerArgs *)arg;
    GameState gs;
    SplitMix64 rng;
    for (int idx = a->start_idx; idx < a->end_idx; idx++) {
        engine_init_game(&gs, &rng, a->seeds[idx], a->mode, a->target);
        while (!gs.done) {
            int move = 0;
            if (a->solver_mode == G5_HYBRID_1PLY) {
                move = choose_hybrid_1ply(&gs, a->gamma, a->nt_scale, a->cem_scale, a->nt_weights, a->cem_weights);
            } else if (a->solver_mode == G5_HYBRID_2PLY) {
                int moves[NUM_CELLS];
                double scores[NUM_CELLS];
                score_hybrid_2ply_all(&gs, a->gamma, a->nt_scale, a->cem_scale, a->nt_weights, a->cem_weights, moves, scores);
                move = moves[0];
            } else if (a->solver_mode == G5_ADAPTIVE_3PLY) {
                move = choose_adaptive_3ply(&gs, a->gamma, a->nt_scale, a->cem_scale, a->nt_weights, a->cem_weights, a->trig_slots, a->top_k, 2);
            } else {
                move = choose_crisis_rollout(
                    &gs, a->gamma, a->nt_scale, a->cem_scale, a->nt_weights, a->cem_weights,
                    a->trig_slots, a->trig_empty, a->trig_rem,
                    a->top_k, a->n_rollouts, a->horizon, a->use_hybrid_base,
                    a->seeds[idx], a->use_3ply_too
                );
            }
            engine_step(&gs, &rng, move);
        }
        a->out_cleared[idx] = gs.cleared_total;
        a->out_moves[idx] = gs.moves;
        a->out_won[idx] = gs.won;
    }
    return NULL;
}

void gen5_eval_batch(
    int solver_mode,
    int mode,
    int target,
    double gamma,
    double nt_scale,
    double cem_scale,
    const double *nt_weights,
    const double *cem_weights,
    int trig_slots,
    int trig_empty,
    int trig_rem,
    int top_k,
    int n_rollouts,
    int horizon,
    int use_hybrid_base,
    int use_3ply_too,
    const uint64_t *seeds,
    int n_games,
    int n_threads,
    int32_t *out_cleared,
    int32_t *out_moves,
    uint8_t *out_won
) {
    ntuple_init_tables();
    if (n_threads <= 1 || n_games < n_threads) {
        G5WorkerArgs args = {
            solver_mode, mode, target, gamma, nt_scale, cem_scale, nt_weights, cem_weights,
            trig_slots, trig_empty, trig_rem, top_k, n_rollouts, horizon, use_hybrid_base, use_3ply_too,
            seeds, 0, n_games, out_cleared, out_moves, out_won
        };
        g5_worker(&args);
        return;
    }
    if (n_threads > 32) n_threads = 32;
    pthread_t threads[32];
    G5WorkerArgs args[32];
    int chunk = n_games / n_threads;
    int rem = n_games % n_threads;
    int cur = 0;
    for (int t = 0; t < n_threads; t++) {
        int len = chunk + (t < rem ? 1 : 0);
        args[t] = (G5WorkerArgs){
            solver_mode, mode, target, gamma, nt_scale, cem_scale, nt_weights, cem_weights,
            trig_slots, trig_empty, trig_rem, top_k, n_rollouts, horizon, use_hybrid_base, use_3ply_too,
            seeds, cur, cur + len, out_cleared, out_moves, out_won
        };
        cur += len;
        pthread_create(&threads[t], NULL, g5_worker, &args[t]);
    }
    for (int t = 0; t < n_threads; t++) pthread_join(threads[t], NULL);
}
