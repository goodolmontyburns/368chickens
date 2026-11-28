#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GRID_SIZE 6
#define NUM_CELLS 36
#define NUM_TYPES 4
#define NUM_FEATURES 26

/* Solver types */
#define SOLVER_RANDOM 0
#define SOLVER_GREEDY 1
#define SOLVER_LINEAR_1PLY 2
#define SOLVER_EXPECTIMAX_2PLY 3
#define SOLVER_EXPECTIMAX_2PLY_BEAM8 4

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

static inline int validate_pos(const uint8_t *b, int idx, uint8_t is_h) {
    if (idx < 0 || idx >= NUM_CELLS) return 0;
    if (is_h) {
        return (idx % GRID_SIZE) != (GRID_SIZE - 1) && b[idx] == 0 && b[idx + 1] == 0;
    } else {
        return idx >= GRID_SIZE && b[idx] == 0 && b[idx - GRID_SIZE] == 0;
    }
}

static inline int get_legal_moves(const uint8_t *b, uint8_t is_h, int *out_moves) {
    int count = 0;
    if (is_h) {
        for (int y = 0; y < GRID_SIZE; y++) {
            int base = y * GRID_SIZE;
            for (int x = 0; x < GRID_SIZE - 1; x++) {
                int idx = base + x;
                if (b[idx] == 0 && b[idx + 1] == 0) {
                    out_moves[count++] = idx;
                }
            }
        }
    } else {
        for (int idx = GRID_SIZE; idx < NUM_CELLS; idx++) {
            if (b[idx] == 0 && b[idx - GRID_SIZE] == 0) {
                out_moves[count++] = idx;
            }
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

/* Fast exact line-clearing checking only lines touched by the placed domino */
static inline int apply_place_and_clear(uint8_t *b, int idx, uint8_t c1, uint8_t c2, uint8_t is_h) {
    int x1, y1, x2, y2;
    if (is_h) {
        b[idx] = c1;
        b[idx + 1] = c2;
        x1 = idx % GRID_SIZE; y1 = idx / GRID_SIZE;
        x2 = x1 + 1; y2 = y1;
    } else {
        b[idx - GRID_SIZE] = c2;
        b[idx] = c1;
        x1 = idx % GRID_SIZE; y1 = idx / GRID_SIZE;
        x2 = x1; y2 = y1 - 1;
    }

    uint64_t clear_mask = 0;

    /* Check affected horizontal row(s): y1, and y2 if vertical */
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

    /* Check affected vertical col(s): x1, and x2 if horizontal */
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

static inline int add_piece(GameState *gs, SplitMix64 *rng) {
    uint8_t c1, c2, is_h;
    sm64_next_piece(rng, &c1, &c2, &is_h);
    if (count_legal_moves(gs->board, is_h) > 0) {
        gs->c1 = c1;
        gs->c2 = c2;
        gs->is_h = is_h;
        return 1;
    }
    is_h = (uint8_t)(!is_h);
    if (count_legal_moves(gs->board, is_h) > 0) {
        gs->c1 = c1;
        gs->c2 = c2;
        gs->is_h = is_h;
        return 1;
    }
    gs->done = 1;
    gs->won = 0;
    return 0;
}

void engine_init_game(GameState *gs, SplitMix64 *rng, uint64_t seed, int mode, int target) {
    memset(gs, 0, sizeof(GameState));
    rng->state = seed;
    gs->remaining = target;
    if (mode == 1) { /* initial mode */
        gs->board[14] = 1;
        gs->board[15] = 1;
        gs->c1 = 1;
        gs->c2 = 2;
        gs->is_h = 0;
    } else {
        add_piece(gs, rng);
    }
}

int engine_step(GameState *gs, SplitMix64 *rng, int idx) {
    if (gs->done) return -1;
    if (!validate_pos(gs->board, idx, gs->is_h)) return -2;

    int cleared = apply_place_and_clear(gs->board, idx, gs->c1, gs->c2, gs->is_h);
    gs->moves++;
    if (cleared > 0) {
        gs->cleared_total += cleared;
        gs->remaining -= cleared;
        if (gs->remaining <= 0) {
            gs->remaining = 0;
            gs->done = 1;
            gs->won = 1;
            return cleared;
        }
    }
    add_piece(gs, rng);
    return cleared;
}

/*
 * Feature vector phi(afterstate, cleared):
 *  0: cleared (immediate tiles cleared)
 *  1: empty_count
 *  2: valid_h + valid_v (total valid placements)
 *  3: min(valid_h, valid_v)
 *  4: isolated_empties (0 empty orthogonal neighbors)
 *  5: deg1_empties (1 empty orthogonal neighbor)
 *  6: empty_2x2 (count of 2x2 empty blocks)
 *  7: parity_imbalance (|empty_white - empty_black|)
 *  8: live_twos (2-in-a-row matching color with reachable empty cell)
 *  9: dead_twos (2-in-a-row matching color with isolated empty cell)
 * 10: intersection_threats (reachable empty cell completing >=2 lines of same color)
 * 11: same_adj (orthogonal identical color pairs)
 * 12: diff_adj (orthogonal mismatched color pairs)
 * 13: clean_lines (rows/cols with >=1 chicken and <=1 distinct color)
 * 14: polluted_lines (rows/cols with >=3 distinct colors)
 * 15: color_dispersion (sum over colors present of bounding-box half-perimeter)
 * 16: center_filled (number of filled cells in inner 4x4)
 * 17: empty_sq_deficit ((36 - empty_count)^2 / 100.0) -- nonlinear crowding penalty
 * 18: isolated_sq (isolated_empties^2) -- nonlinear hole penalty
 * 19: max_component_empty (largest connected component of empty cells)
 */
void extract_features(const uint8_t *b, int cleared, double *f) {
    int empty_count = 0;
    int valid_h = 0, valid_v = 0;
    int isolated = 0, deg1 = 0;
    int empty_w = 0, empty_b = 0;
    int same_adj = 0, diff_adj = 0;
    int center_filled = 0;
    int empty_deg[NUM_CELLS];

    int min_x[5] = {9, 9, 9, 9, 9}, max_x[5] = {-1, -1, -1, -1, -1};
    int min_y[5] = {9, 9, 9, 9, 9}, max_y[5] = {-1, -1, -1, -1, -1};
    int color_cnt[5] = {0, 0, 0, 0, 0};

    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE; x++) {
            int i = base + x;
            uint8_t v = b[i];
            if (v == 0) {
                empty_count++;
                if (((x + y) & 1) == 0) empty_w++; else empty_b++;
                int deg = 0;
                if (x > 0 && b[i - 1] == 0) deg++;
                if (x < GRID_SIZE - 1 && b[i + 1] == 0) { deg++; valid_h++; }
                if (y > 0 && b[i - GRID_SIZE] == 0) { deg++; valid_v++; }
                if (y < GRID_SIZE - 1 && b[i + GRID_SIZE] == 0) deg++;
                empty_deg[i] = deg;
                if (deg == 0) isolated++;
                else if (deg == 1) deg1++;
            } else {
                empty_deg[i] = -1;
                color_cnt[v]++;
                if (x < min_x[v]) min_x[v] = x;
                if (x > max_x[v]) max_x[v] = x;
                if (y < min_y[v]) min_y[v] = y;
                if (y > max_y[v]) max_y[v] = y;
                if (x >= 1 && x <= 4 && y >= 1 && y <= 4) center_filled++;
                if (x < GRID_SIZE - 1 && b[i + 1] != 0) {
                    if (b[i + 1] == v) same_adj++; else diff_adj++;
                }
                if (y < GRID_SIZE - 1 && b[i + GRID_SIZE] != 0) {
                    if (b[i + GRID_SIZE] == v) same_adj++; else diff_adj++;
                }
            }
        }
    }

    int empty_2x2 = 0;
    for (int y = 0; y < GRID_SIZE - 1; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE - 1; x++) {
            int i = base + x;
            if (b[i] == 0 && b[i + 1] == 0 && b[i + GRID_SIZE] == 0 && b[i + GRID_SIZE + 1] == 0) {
                empty_2x2++;
            }
        }
    }

    /* 2-in-a-row threats and intersection threats */
    int live_twos = 0, dead_twos = 0;
    uint8_t h_threat_mask[NUM_CELLS];
    uint8_t v_threat_mask[NUM_CELLS];
    memset(h_threat_mask, 0, sizeof(h_threat_mask));
    memset(v_threat_mask, 0, sizeof(v_threat_mask));

    /* Horizontal windows of length 3 */
    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x <= GRID_SIZE - 3; x++) {
            uint8_t a = b[base + x], c = b[base + x + 1], d = b[base + x + 2];
            int empty_idx = -1;
            uint8_t col = 0;
            if (a == 0 && c != 0 && c == d) { empty_idx = base + x; col = c; }
            else if (c == 0 && a != 0 && a == d) { empty_idx = base + x + 1; col = a; }
            else if (d == 0 && a != 0 && a == c) { empty_idx = base + x + 2; col = a; }
            if (empty_idx >= 0) {
                if (empty_deg[empty_idx] > 0) {
                    live_twos++;
                    h_threat_mask[empty_idx] |= (uint8_t)(1u << (col - 1));
                } else {
                    dead_twos++;
                }
            }
        }
    }

    /* Vertical windows of length 3 */
    for (int x = 0; x < GRID_SIZE; x++) {
        for (int y = 0; y <= GRID_SIZE - 3; y++) {
            int i0 = y * GRID_SIZE + x;
            int i1 = i0 + GRID_SIZE;
            int i2 = i1 + GRID_SIZE;
            uint8_t a = b[i0], c = b[i1], d = b[i2];
            int empty_idx = -1;
            uint8_t col = 0;
            if (a == 0 && c != 0 && c == d) { empty_idx = i0; col = c; }
            else if (c == 0 && a != 0 && a == d) { empty_idx = i1; col = a; }
            else if (d == 0 && a != 0 && a == c) { empty_idx = i2; col = a; }
            if (empty_idx >= 0) {
                if (empty_deg[empty_idx] > 0) {
                    live_twos++;
                    v_threat_mask[empty_idx] |= (uint8_t)(1u << (col - 1));
                } else {
                    dead_twos++;
                }
            }
        }
    }

    int intersections = 0;
    uint8_t colors_live_mask = 0;
    for (int i = 0; i < NUM_CELLS; i++) {
        uint8_t comb = h_threat_mask[i] | v_threat_mask[i];
        colors_live_mask |= comb;
        if (h_threat_mask[i] & v_threat_mask[i]) intersections++;
    }
    int colors_with_live_twos = __builtin_popcount(colors_live_mask);

    /* Exact bitmask of (c1, c2) out of 32 next pieces that have an immediate clearing move */
    uint8_t cell_threat[NUM_CELLS];
    for (int i = 0; i < NUM_CELLS; i++) cell_threat[i] = h_threat_mask[i] | v_threat_mask[i];

    uint8_t h_c1_any = 0, h_c2_any = 0, h_dbl = 0;
    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE - 1; x++) {
            int i = base + x;
            if (b[i] == 0 && b[i + 1] == 0) {
                h_c1_any |= cell_threat[i];
                h_c2_any |= cell_threat[i + 1];
                if (x > 0 && b[i - 1] != 0) h_dbl |= (uint8_t)(1u << (b[i - 1] - 1));
                if (x + 2 < GRID_SIZE && b[i + 2] != 0) h_dbl |= (uint8_t)(1u << (b[i + 2] - 1));
            }
        }
    }
    uint8_t v_c1_any = 0, v_c2_any = 0, v_dbl = 0;
    for (int idx = GRID_SIZE; idx < NUM_CELLS; idx++) {
        if (b[idx] == 0 && b[idx - GRID_SIZE] == 0) {
            int y = idx / GRID_SIZE;
            v_c1_any |= cell_threat[idx];
            v_c2_any |= cell_threat[idx - GRID_SIZE];
            if (y - 2 >= 0 && b[idx - 2 * GRID_SIZE] != 0) v_dbl |= (uint8_t)(1u << (b[idx - 2 * GRID_SIZE] - 1));
            if (y + 1 < GRID_SIZE && b[idx + GRID_SIZE] != 0) v_dbl |= (uint8_t)(1u << (b[idx + GRID_SIZE] - 1));
        }
    }
    uint16_t h_piece_clear_mask = 0, v_piece_clear_mask = 0;
    for (int c = 0; c < 4; c++) {
        uint8_t bit = (uint8_t)(1u << c);
        if (h_c1_any & bit) h_piece_clear_mask |= (uint16_t)(0x000Fu << (4 * c));
        if (h_c2_any & bit) h_piece_clear_mask |= (uint16_t)(0x1111u << c);
        if (h_dbl & bit) h_piece_clear_mask |= (uint16_t)(1u << (5 * c));
        if (v_c1_any & bit) v_piece_clear_mask |= (uint16_t)(0x000Fu << (4 * c));
        if (v_c2_any & bit) v_piece_clear_mask |= (uint16_t)(0x1111u << c);
        if (v_dbl & bit) v_piece_clear_mask |= (uint16_t)(1u << (5 * c));
    }
    int clearable_h = __builtin_popcount(h_piece_clear_mask);
    int clearable_v = __builtin_popcount(v_piece_clear_mask);
    int clearable_32 = (valid_h > 0 && valid_v > 0) ? (clearable_h + clearable_v)
                      : (valid_h > 0 ? 2 * clearable_h : 2 * clearable_v);

    /* Row/col color purity */
    int clean_lines = 0, polluted_lines = 0;
    for (int y = 0; y < GRID_SIZE; y++) {
        int mask = 0;
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE; x++) {
            uint8_t v = b[base + x];
            if (v) mask |= (1 << (v - 1));
        }
        int distinct = __builtin_popcount(mask);
        if (distinct == 1) clean_lines++;
        else if (distinct >= 3) polluted_lines++;
    }
    for (int x = 0; x < GRID_SIZE; x++) {
        int mask = 0;
        for (int y = 0; y < GRID_SIZE; y++) {
            uint8_t v = b[y * GRID_SIZE + x];
            if (v) mask |= (1 << (v - 1));
        }
        int distinct = __builtin_popcount(mask);
        if (distinct == 1) clean_lines++;
        else if (distinct >= 3) polluted_lines++;
    }

    int dispersion = 0;
    for (int v = 1; v <= 4; v++) {
        if (color_cnt[v] >= 2) {
            dispersion += (max_x[v] - min_x[v]) + (max_y[v] - min_y[v]);
        }
    }

    /* Bitboard connected components of empty cells + component-wise parity waste */
    static const uint64_t X0_MASK = 0x041041041ULL;
    static const uint64_t X5_MASK = 0x820820820ULL;
    static const uint64_t WHITE_MASK = 0xA95A95A95ULL;
    static const uint64_t BLACK_MASK = 0x56A56A56AULL;
    uint64_t empty_mask = 0;
    for (int i = 0; i < NUM_CELLS; i++) {
        if (b[i] == 0) empty_mask |= (1ULL << i);
    }
    int max_comp = 0;
    int comp_parity_waste = 0;
    uint64_t rem_empty = empty_mask;
    while (rem_empty) {
        uint64_t comp = rem_empty & (~rem_empty + 1ULL);
        for (;;) {
            uint64_t next = (comp | ((comp << 1) & ~X0_MASK) | ((comp >> 1) & ~X5_MASK) | (comp << 6) | (comp >> 6)) & empty_mask;
            if (next == comp) break;
            comp = next;
        }
        rem_empty &= ~comp;
        int sz = __builtin_popcountll(comp);
        if (sz > max_comp) max_comp = sz;
        int cw = __builtin_popcountll(comp & WHITE_MASK);
        int cb = __builtin_popcountll(comp & BLACK_MASK);
        comp_parity_waste += (cw > cb ? cw - cb : cb - cw);
    }

    int filled = NUM_CELLS - empty_count;
    int total_slots = valid_h + valid_v;
    int min_hv = valid_h < valid_v ? valid_h : valid_v;
    int color_singles = 0;
    for (int v = 1; v <= 4; v++) {
        if (color_cnt[v] == 1) color_singles++;
    }

    f[0] = (double)cleared;
    f[1] = (double)empty_count;
    f[2] = (double)total_slots;
    f[3] = (double)min_hv;
    f[4] = (double)isolated;
    f[5] = (double)deg1;
    f[6] = (double)empty_2x2;
    f[7] = (double)(empty_w > empty_b ? empty_w - empty_b : empty_b - empty_w);
    f[8] = (double)live_twos;
    f[9] = (double)dead_twos;
    f[10] = (double)intersections;
    f[11] = (double)same_adj;
    f[12] = (double)diff_adj;
    f[13] = (double)clean_lines;
    f[14] = (double)polluted_lines;
    f[15] = (double)dispersion;
    f[16] = (double)center_filled;
    f[17] = (double)(filled * filled) / 100.0;
    f[18] = (double)(isolated * isolated);
    f[19] = (double)max_comp;
    f[20] = (double)colors_with_live_twos;
    f[21] = (double)clearable_32 / 32.0;
    f[22] = (double)comp_parity_waste;
    f[23] = 1.0 / (double)(total_slots + 1);
    f[24] = 1.0 / (double)(min_hv + 1);
    f[25] = (double)color_singles;
}

static inline double eval_linear_board(const uint8_t *b, int cleared, int rem_after, const double *w) {
    if (rem_after <= 0) return 1e9;
    int valid_h = count_legal_moves(b, 1);
    int valid_v = count_legal_moves(b, 0);
    if (valid_h + valid_v == 0) return -1e9;

    double f[NUM_FEATURES];
    extract_features(b, cleared, f);
    double s = 0.0;
    for (int i = 0; i < NUM_FEATURES; i++) {
        s += w[i] * f[i];
    }
    return s;
}

int choose_move_random(const GameState *gs, SplitMix64 *rng) {
    int moves[NUM_CELLS];
    int n = get_legal_moves(gs->board, gs->is_h, moves);
    return moves[sm64_next(rng) % (uint64_t)n];
}

int choose_move_greedy(const GameState *gs) {
    int moves[NUM_CELLS];
    int n = get_legal_moves(gs->board, gs->is_h, moves);
    int best_move = moves[0];
    int best_cleared = -1;
    int best_slots = -1;
    uint8_t tmp[NUM_CELLS];
    for (int i = 0; i < n; i++) {
        int m = moves[i];
        memcpy(tmp, gs->board, NUM_CELLS);
        int cl = apply_place_and_clear(tmp, m, gs->c1, gs->c2, gs->is_h);
        int slots = count_legal_moves(tmp, 1) + count_legal_moves(tmp, 0);
        if (cl > best_cleared || (cl == best_cleared && slots > best_slots)) {
            best_cleared = cl;
            best_slots = slots;
            best_move = m;
        }
    }
    return best_move;
}

int choose_move_linear_1ply(const GameState *gs, const double *w) {
    int moves[NUM_CELLS];
    int n = get_legal_moves(gs->board, gs->is_h, moves);
    int best_move = moves[0];
    double best_val = -1e18;
    uint8_t tmp[NUM_CELLS];
    for (int i = 0; i < n; i++) {
        int m = moves[i];
        memcpy(tmp, gs->board, NUM_CELLS);
        int cl = apply_place_and_clear(tmp, m, gs->c1, gs->c2, gs->is_h);
        double v = eval_linear_board(tmp, cl, gs->remaining - cl, w);
        if (v > best_val) {
            best_val = v;
            best_move = m;
        }
    }
    return best_move;
}

/* Split structural vs color evaluation so 2-ply Expectimax caches structural score when cl2==0 */
static inline double eval_structural_only(const uint8_t *b, const double *w, int *out_empty_deg, int *out_valid_h, int *out_valid_v, int *out_total_slots) {
    static const uint64_t X0_MASK = 0x041041041ULL;
    static const uint64_t X5_MASK = 0x820820820ULL;
    static const uint64_t WHITE_MASK = 0xA95A95A95ULL;
    static const uint64_t BLACK_MASK = 0x56A56A56AULL;

    int empty_count = 0;
    int valid_h = 0, valid_v = 0;
    int isolated = 0, deg1 = 0;
    int empty_w = 0, empty_b = 0;
    int center_filled = 0;
    uint64_t empty_mask = 0;

    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE; x++) {
            int i = base + x;
            if (b[i] == 0) {
                empty_count++;
                empty_mask |= (1ULL << i);
                if (((x + y) & 1) == 0) empty_w++; else empty_b++;
                int deg = 0;
                if (x > 0 && b[i - 1] == 0) deg++;
                if (x < GRID_SIZE - 1 && b[i + 1] == 0) { deg++; valid_h++; }
                if (y > 0 && b[i - GRID_SIZE] == 0) { deg++; valid_v++; }
                if (y < GRID_SIZE - 1 && b[i + GRID_SIZE] == 0) deg++;
                out_empty_deg[i] = deg;
                if (deg == 0) isolated++;
                else if (deg == 1) deg1++;
            } else {
                out_empty_deg[i] = -1;
                if (x >= 1 && x <= 4 && y >= 1 && y <= 4) center_filled++;
            }
        }
    }
    *out_valid_h = valid_h;
    *out_valid_v = valid_v;
    int total_slots = valid_h + valid_v;
    *out_total_slots = total_slots;
    if (total_slots == 0) return -1e9;

    int empty_2x2 = 0;
    for (int y = 0; y < GRID_SIZE - 1; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE - 1; x++) {
            int i = base + x;
            if (b[i] == 0 && b[i + 1] == 0 && b[i + GRID_SIZE] == 0 && b[i + GRID_SIZE + 1] == 0) empty_2x2++;
        }
    }

    int max_comp = 0, comp_parity_waste = 0;
    uint64_t rem_empty = empty_mask;
    while (rem_empty) {
        uint64_t comp = rem_empty & (~rem_empty + 1ULL);
        for (;;) {
            uint64_t next = (comp | ((comp << 1) & ~X0_MASK) | ((comp >> 1) & ~X5_MASK) | (comp << 6) | (comp >> 6)) & empty_mask;
            if (next == comp) break;
            comp = next;
        }
        rem_empty &= ~comp;
        int sz = __builtin_popcountll(comp);
        if (sz > max_comp) max_comp = sz;
        int cw = __builtin_popcountll(comp & WHITE_MASK);
        int cb = __builtin_popcountll(comp & BLACK_MASK);
        comp_parity_waste += (cw > cb ? cw - cb : cb - cw);
    }

    int filled = NUM_CELLS - empty_count;
    int min_hv = valid_h < valid_v ? valid_h : valid_v;
    return w[1] * (double)empty_count
         + w[2] * (double)total_slots
         + w[3] * (double)min_hv
         + w[4] * (double)isolated
         + w[5] * (double)deg1
         + w[6] * (double)empty_2x2
         + w[7] * (double)(empty_w > empty_b ? empty_w - empty_b : empty_b - empty_w)
         + w[16] * (double)center_filled
         + w[17] * ((double)(filled * filled) / 100.0)
         + w[18] * (double)(isolated * isolated)
         + w[19] * (double)max_comp
         + w[22] * (double)comp_parity_waste
         + w[23] * (1.0 / (double)(total_slots + 1))
         + w[24] * (1.0 / (double)(min_hv + 1));
}

static inline double eval_color_only(const uint8_t *b, int cleared, const int *empty_deg, int valid_h, int valid_v, const double *w) {
    int same_adj = 0, diff_adj = 0;
    int min_x[5] = {9, 9, 9, 9, 9}, max_x[5] = {-1, -1, -1, -1, -1};
    int min_y[5] = {9, 9, 9, 9, 9}, max_y[5] = {-1, -1, -1, -1, -1};
    int color_cnt[5] = {0, 0, 0, 0, 0};

    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE; x++) {
            int i = base + x;
            uint8_t v = b[i];
            if (v != 0) {
                color_cnt[v]++;
                if (x < min_x[v]) min_x[v] = x;
                if (x > max_x[v]) max_x[v] = x;
                if (y < min_y[v]) min_y[v] = y;
                if (y > max_y[v]) max_y[v] = y;
                if (x < GRID_SIZE - 1 && b[i + 1] != 0) {
                    if (b[i + 1] == v) same_adj++; else diff_adj++;
                }
                if (y < GRID_SIZE - 1 && b[i + GRID_SIZE] != 0) {
                    if (b[i + GRID_SIZE] == v) same_adj++; else diff_adj++;
                }
            }
        }
    }

    int live_twos = 0, dead_twos = 0;
    uint8_t h_threat_mask[NUM_CELLS], v_threat_mask[NUM_CELLS];
    memset(h_threat_mask, 0, sizeof(h_threat_mask));
    memset(v_threat_mask, 0, sizeof(v_threat_mask));

    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x <= GRID_SIZE - 3; x++) {
            uint8_t a = b[base + x], c = b[base + x + 1], d = b[base + x + 2];
            int empty_idx = -1;
            uint8_t col = 0;
            if (a == 0 && c != 0 && c == d) { empty_idx = base + x; col = c; }
            else if (c == 0 && a != 0 && a == d) { empty_idx = base + x + 1; col = a; }
            else if (d == 0 && a != 0 && a == c) { empty_idx = base + x + 2; col = a; }
            if (empty_idx >= 0) {
                if (empty_deg[empty_idx] > 0) { live_twos++; h_threat_mask[empty_idx] |= (uint8_t)(1u << (col - 1)); }
                else dead_twos++;
            }
        }
    }
    for (int x = 0; x < GRID_SIZE; x++) {
        for (int y = 0; y <= GRID_SIZE - 3; y++) {
            int i0 = y * GRID_SIZE + x, i1 = i0 + GRID_SIZE, i2 = i1 + GRID_SIZE;
            uint8_t a = b[i0], c = b[i1], d = b[i2];
            int empty_idx = -1;
            uint8_t col = 0;
            if (a == 0 && c != 0 && c == d) { empty_idx = i0; col = c; }
            else if (c == 0 && a != 0 && a == d) { empty_idx = i1; col = a; }
            else if (d == 0 && a != 0 && a == c) { empty_idx = i2; col = a; }
            if (empty_idx >= 0) {
                if (empty_deg[empty_idx] > 0) { live_twos++; v_threat_mask[empty_idx] |= (uint8_t)(1u << (col - 1)); }
                else dead_twos++;
            }
        }
    }

    int intersections = 0;
    uint8_t colors_live_mask = 0;
    uint8_t cell_threat[NUM_CELLS];
    for (int i = 0; i < NUM_CELLS; i++) {
        uint8_t comb = h_threat_mask[i] | v_threat_mask[i];
        cell_threat[i] = comb;
        colors_live_mask |= comb;
        if (h_threat_mask[i] & v_threat_mask[i]) intersections++;
    }
    int colors_with_live_twos = __builtin_popcount(colors_live_mask);

    uint8_t h_c1_any = 0, h_c2_any = 0, h_dbl = 0;
    for (int y = 0; y < GRID_SIZE; y++) {
        int base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE - 1; x++) {
            int i = base + x;
            if (b[i] == 0 && b[i + 1] == 0) {
                h_c1_any |= cell_threat[i];
                h_c2_any |= cell_threat[i + 1];
                if (x > 0 && b[i - 1] != 0) h_dbl |= (uint8_t)(1u << (b[i - 1] - 1));
                if (x + 2 < GRID_SIZE && b[i + 2] != 0) h_dbl |= (uint8_t)(1u << (b[i + 2] - 1));
            }
        }
    }
    uint8_t v_c1_any = 0, v_c2_any = 0, v_dbl = 0;
    for (int idx = GRID_SIZE; idx < NUM_CELLS; idx++) {
        if (b[idx] == 0 && b[idx - GRID_SIZE] == 0) {
            int y = idx / GRID_SIZE;
            v_c1_any |= cell_threat[idx];
            v_c2_any |= cell_threat[idx - GRID_SIZE];
            if (y - 2 >= 0 && b[idx - 2 * GRID_SIZE] != 0) v_dbl |= (uint8_t)(1u << (b[idx - 2 * GRID_SIZE] - 1));
            if (y + 1 < GRID_SIZE && b[idx + GRID_SIZE] != 0) v_dbl |= (uint8_t)(1u << (b[idx + GRID_SIZE] - 1));
        }
    }
    uint16_t h_piece_clear_mask = 0, v_piece_clear_mask = 0;
    for (int c = 0; c < 4; c++) {
        uint8_t bit = (uint8_t)(1u << c);
        if (h_c1_any & bit) h_piece_clear_mask |= (uint16_t)(0x000Fu << (4 * c));
        if (h_c2_any & bit) h_piece_clear_mask |= (uint16_t)(0x1111u << c);
        if (h_dbl & bit) h_piece_clear_mask |= (uint16_t)(1u << (5 * c));
        if (v_c1_any & bit) v_piece_clear_mask |= (uint16_t)(0x000Fu << (4 * c));
        if (v_c2_any & bit) v_piece_clear_mask |= (uint16_t)(0x1111u << c);
        if (v_dbl & bit) v_piece_clear_mask |= (uint16_t)(1u << (5 * c));
    }
    int clearable_h = __builtin_popcount(h_piece_clear_mask);
    int clearable_v = __builtin_popcount(v_piece_clear_mask);
    int clearable_32 = (valid_h > 0 && valid_v > 0) ? (clearable_h + clearable_v)
                      : (valid_h > 0 ? 2 * clearable_h : 2 * clearable_v);

    int clean_lines = 0, polluted_lines = 0;
    for (int y = 0; y < GRID_SIZE; y++) {
        int mask = 0, base = y * GRID_SIZE;
        for (int x = 0; x < GRID_SIZE; x++) { uint8_t v = b[base + x]; if (v) mask |= (1 << (v - 1)); }
        int d = __builtin_popcount(mask);
        if (d == 1) clean_lines++; else if (d >= 3) polluted_lines++;
    }
    for (int x = 0; x < GRID_SIZE; x++) {
        int mask = 0;
        for (int y = 0; y < GRID_SIZE; y++) { uint8_t v = b[y * GRID_SIZE + x]; if (v) mask |= (1 << (v - 1)); }
        int d = __builtin_popcount(mask);
        if (d == 1) clean_lines++; else if (d >= 3) polluted_lines++;
    }

    int dispersion = 0, color_singles = 0;
    for (int v = 1; v <= 4; v++) {
        if (color_cnt[v] >= 2) dispersion += (max_x[v] - min_x[v]) + (max_y[v] - min_y[v]);
        else if (color_cnt[v] == 1) color_singles++;
    }

    return w[0] * (double)cleared
         + w[8] * (double)live_twos
         + w[9] * (double)dead_twos
         + w[10] * (double)intersections
         + w[11] * (double)same_adj
         + w[12] * (double)diff_adj
         + w[13] * (double)clean_lines
         + w[14] * (double)polluted_lines
         + w[15] * (double)dispersion
         + w[20] * (double)colors_with_live_twos
         + w[21] * ((double)clearable_32 / 32.0)
         + w[25] * (double)color_singles;
}

/* Shared core for exact 2-ply Expectimax (beam_k <= 0 means all root moves) */
static int choose_move_expectimax2_core(const GameState *gs, const double *w, double gamma, int beam_k) {
    int moves1[NUM_CELLS];
    int n1 = get_legal_moves(gs->board, gs->is_h, moves1);
    int best_move = moves1[0];
    double best_val = -1e18;

    uint8_t b1[NUM_CELLS];
    uint8_t b2[NUM_CELLS];
    int h_slots[NUM_CELLS];
    int v_slots[NUM_CELLS];
    double h_struct[NUM_CELLS], v_struct[NUM_CELLS];
    int h_vh[NUM_CELLS], h_vv[NUM_CELLS], h_ts[NUM_CELLS];
    int v_vh[NUM_CELLS], v_vv[NUM_CELLS], v_ts[NUM_CELLS];
    int h_deg[NUM_CELLS][NUM_CELLS], v_deg[NUM_CELLS][NUM_CELLS];

    int cand_moves[NUM_CELLS];
    int n_cands = n1;
    if (beam_k > 0 && n1 > beam_k) {
        double s1[NUM_CELLS];
        int cl_arr[NUM_CELLS];
        int order[NUM_CELLS];
        for (int i = 0; i < n1; i++) {
            memcpy(b1, gs->board, NUM_CELLS);
            int cl1 = apply_place_and_clear(b1, moves1[i], gs->c1, gs->c2, gs->is_h);
            int rem1 = gs->remaining - cl1;
            if (rem1 <= 0) return moves1[i];
            cl_arr[i] = cl1;
            s1[i] = eval_linear_board(b1, cl1, rem1, w);
            order[i] = i;
        }
        /* Partial insertion sort descending by 1-ply score */
        for (int i = 0; i < n1 - 1; i++) {
            int max_j = i;
            for (int j = i + 1; j < n1; j++) {
                if (s1[order[j]] > s1[order[max_j]]) max_j = j;
            }
            if (max_j != i) { int t = order[i]; order[i] = order[max_j]; order[max_j] = t; }
        }
        uint8_t picked[NUM_CELLS];
        memset(picked, 0, sizeof(picked));
        n_cands = 0;
        for (int i = 0; i < beam_k && i < n1; i++) {
            int idx = order[i];
            cand_moves[n_cands++] = moves1[idx];
            picked[idx] = 1;
        }
        for (int i = beam_k; i < n1 && n_cands < beam_k + 2; i++) {
            int idx = order[i];
            if (cl_arr[idx] > 0 && !picked[idx]) {
                cand_moves[n_cands++] = moves1[idx];
                picked[idx] = 1;
            }
        }
    } else {
        for (int i = 0; i < n1; i++) cand_moves[i] = moves1[i];
    }

    for (int i = 0; i < n_cands; i++) {
        int m1 = cand_moves[i];
        memcpy(b1, gs->board, NUM_CELLS);
        int cl1 = apply_place_and_clear(b1, m1, gs->c1, gs->c2, gs->is_h);
        int rem1 = gs->remaining - cl1;
        if (rem1 <= 0) return m1;

        int nh = get_legal_moves(b1, 1, h_slots);
        int nv = get_legal_moves(b1, 0, v_slots);
        if (nh == 0 && nv == 0) {
            double v = (double)cl1 - 1e9;
            if (v > best_val) { best_val = v; best_move = m1; }
            continue;
        }

        /* Precompute structural eval for each slot assuming cl2 == 0 (shared across all 16 color pairs!) */
        for (int j = 0; j < nh; j++) {
            memcpy(b2, b1, NUM_CELLS);
            b2[h_slots[j]] = 1; b2[h_slots[j] + 1] = 1;
            h_struct[j] = eval_structural_only(b2, w, h_deg[j], &h_vh[j], &h_vv[j], &h_ts[j]);
        }
        for (int j = 0; j < nv; j++) {
            memcpy(b2, b1, NUM_CELLS);
            b2[v_slots[j]] = 1; b2[v_slots[j] - GRID_SIZE] = 1;
            v_struct[j] = eval_structural_only(b2, w, v_deg[j], &v_vh[j], &v_vv[j], &v_ts[j]);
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
                        double v2;
                        if (rem1 - cl2 <= 0) {
                            v2 = 1e9;
                        } else if (cl2 == 0) {
                            if (h_ts[j] == 0) v2 = -1e9;
                            else v2 = h_struct[j] + eval_color_only(b2, 0, h_deg[j], h_vh[j], h_vv[j], w);
                        } else {
                            v2 = eval_linear_board(b2, cl2, rem1 - cl2, w);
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
                        int cl2 = apply_place_and_clear(b2, v_slots[j], pc1, pc2, 0);
                        double v2;
                        if (rem1 - cl2 <= 0) {
                            v2 = 1e9;
                        } else if (cl2 == 0) {
                            if (v_ts[j] == 0) v2 = -1e9;
                            else v2 = v_struct[j] + eval_color_only(b2, 0, v_deg[j], v_vh[j], v_vv[j], w);
                        } else {
                            v2 = eval_linear_board(b2, cl2, rem1 - cl2, w);
                        }
                        if (v2 > pbest) pbest = v2;
                    }
                    total_ev += weight_v * pbest;
                }
            }
        }

        double val = w[0] * (double)cl1 + gamma * (total_ev / 32.0);
        if (val > best_val) {
            best_val = val;
            best_move = m1;
        }
    }
    return best_move;
}

double eval_linear_board_pub(const uint8_t *b, int cleared, int rem_after, const double *w) {
    return eval_linear_board(b, cleared, rem_after, w);
}

double eval_structural_pub(const uint8_t *b, const double *w, int *out_empty_deg, int *out_valid_h, int *out_valid_v, int *out_total_slots) {
    return eval_structural_only(b, w, out_empty_deg, out_valid_h, out_valid_v, out_total_slots);
}

double eval_color_pub(const uint8_t *b, int cleared, const int *empty_deg, int valid_h, int valid_v, const double *w) {
    return eval_color_only(b, cleared, empty_deg, valid_h, valid_v, w);
}

int choose_move_expectimax2(const GameState *gs, const double *w, double gamma) {
    return choose_move_expectimax2_core(gs, w, gamma, 0);
}

int choose_move_expectimax2_beam8(const GameState *gs, const double *w, double gamma) {
    return choose_move_expectimax2_core(gs, w, gamma, 8);
}

typedef struct {
    int solver_type;
    int mode;
    int target;
    double gamma;
    const double *weights;
    const uint64_t *seeds;
    int start_idx;
    int end_idx;
    int32_t *out_cleared;
    int32_t *out_moves;
    uint8_t *out_won;
} BatchWorkerArgs;

static void *batch_worker(void *arg) {
    BatchWorkerArgs *a = (BatchWorkerArgs *)arg;
    GameState gs;
    SplitMix64 rng;
    for (int idx = a->start_idx; idx < a->end_idx; idx++) {
        engine_init_game(&gs, &rng, a->seeds[idx], a->mode, a->target);
        while (!gs.done) {
            int move = 0;
            if (a->solver_type == SOLVER_RANDOM) {
                move = choose_move_random(&gs, &rng);
            } else if (a->solver_type == SOLVER_GREEDY) {
                move = choose_move_greedy(&gs);
            } else if (a->solver_type == SOLVER_LINEAR_1PLY) {
                move = choose_move_linear_1ply(&gs, a->weights);
            } else if (a->solver_type == SOLVER_EXPECTIMAX_2PLY_BEAM8) {
                move = choose_move_expectimax2_beam8(&gs, a->weights, a->gamma);
            } else {
                move = choose_move_expectimax2(&gs, a->weights, a->gamma);
            }
            engine_step(&gs, &rng, move);
        }
        a->out_cleared[idx] = gs.cleared_total;
        a->out_moves[idx] = gs.moves;
        a->out_won[idx] = gs.won;
    }
    return NULL;
}

void engine_run_batch(
    int solver_type,
    int mode,
    int target,
    double gamma,
    const double *weights,
    const uint64_t *seeds,
    int n_games,
    int n_threads,
    int32_t *out_cleared,
    int32_t *out_moves,
    uint8_t *out_won
) {
    if (n_threads <= 1 || n_games < n_threads) {
        BatchWorkerArgs args = {
            solver_type, mode, target, gamma, weights, seeds,
            0, n_games, out_cleared, out_moves, out_won
        };
        batch_worker(&args);
        return;
    }
    if (n_threads > 32) n_threads = 32;
    pthread_t threads[32];
    BatchWorkerArgs args[32];
    int chunk = n_games / n_threads;
    int rem = n_games % n_threads;
    int cur = 0;
    for (int t = 0; t < n_threads; t++) {
        int len = chunk + (t < rem ? 1 : 0);
        args[t] = (BatchWorkerArgs){
            solver_type, mode, target, gamma, weights, seeds,
            cur, cur + len, out_cleared, out_moves, out_won
        };
        cur += len;
        pthread_create(&threads[t], NULL, batch_worker, &args[t]);
    }
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
    }
}
