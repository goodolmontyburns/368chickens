# Solving *368 Chickens* (`368chickens.com`)

An exact local simulator, literature-guided algorithmic solver progression, and empirical ceiling analysis for the browser puzzle game [*368 Chickens*](https://368chickens.com/).

## Key Findings

* **Maximum Validated Win Rate:** **90.63%** `[89.54%, 91.62%]` across **3,000** disjoint held-out games in standard blank-board (`restart`) mode (**91.90%** `[90.04%, 93.44%]` on the 1,000-game development suite; **90.20%** `[88.20%, 91.89%]` across 1,000 games in first-load `initial` tutorial mode).
* **Champion Algorithm (`Gen4c_Hybrid_Expectimax2`):** Exact 2-ply Expectimax integrating all **32** equiprobable next domino draws (with exact orientation auto-flip semantics), scored by an ensemble of a **10,290-weight Canonical-Color ($D_4 \times S_4$) N-Tuple Network** trained via Temporal Coherence $\text{TD}(0)$ and a **26-feature evaluation vector** tuned via the **Noisy Cross-Entropy Method (CEM)** (`6.0 * V_NTuple + 1.0 * V_CEM`).
* **Endless Survival (`N = 300`):** Mean **2,849.2** chickens cleared (median **1,983**, p90 **6,147**, max **20,542**), beating the doubled **736** level **78.0%** of the time and **1472** **61.3%** of the time.
* **Diminishing Returns:** Consistent adaptive 3-ply Expectimax (`91.70%`) and 128-rollout endgame policy rollouts (`91.60%`) fall inside the champion's 95% confidence interval (`91.90%`), indicating a stochastic ceiling around **~91%–92%** caused by unpreviewed, non-rotatable i.i.d. domino draws on a 6×6 grid.

![368 Chickens Solver Progression](progression.png)

---

## Exact Game Rules (Verified from Source HTML)

Inspecting the inline client JavaScript of `368chickens.com` clarified several critical mechanics compared to casual online summaries:

1. **Grid & Types:** 6×6 grid (36 cells, `0..35`), with **4 distinct chicken types** drawn independently and uniformly at random (doubles occur 25% of the time).
2. **Domino Generation & Orientation Auto-Flip:** Every turn deals one 1×2 domino `(c1, c2)` with a 50/50 horizontal/vertical orientation, no next-piece preview, and no manual rotation. However, if zero legal placements exist in the drawn orientation, `addPiece()` automatically flips orientation while preserving `(c1, c2)`.
3. **Clearing (No Gravity, No Cascades, No Diagonals):** Placing a domino scans all rows and columns for straight orthogonal runs of **3 or more** matching chickens. All qualifying cells are cleared simultaneously in place; remaining chickens **never shift or fall**.
4. **Win & Loss:** Starting from `368` remaining chickens, reaching `<= 0` wins immediately (even if no empty pairs would remain afterward). Loss occurs only when zero adjacent empty pairs exist in either orientation.
5. **Start Modes:** First page load (`initial`) pre-fills squares `14` and `15` with type `1` and deals vertical `(top=2, bottom=1)`. Subsequent games (`restart`) start completely empty with a random domino.

---

## Algorithmic Progression & Results

All algorithms were evaluated on identical fixed seed suites (`DEV_SEED_BASE = 100_000` for `N = 1,000` dev comparisons; `VAL_SEED_BASE = 500_000` for final disjoint validation), completely separate from CEM (`10_000_000+`) and TD (`200_000_000+`) training seeds.

| Generation | Solver | Win368 (%) | 95% Wilson CI | Mean Cleared (368) | Endless Mean (Med) | Speed (ms/game) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Gen 0** | `Gen0_Random` (uniform legal) | 0.00% | [0.00%, 0.38%] | 7.1 | 7.1 (6) | 0.004 |
| **Gen 0** | `Gen0_Greedy` (max immediate clear) | 0.00% | [0.00%, 0.38%] | 31.0 | 31.0 (27) | 0.019 |
| **Gen 1** | `Gen1_Heuristic_1Ply` (20 hand weights) | 6.10% | [4.78%, 7.76%] | 161.4 | 168.2 (138) | 0.328 |
| **Gen 4a** | `Gen4a_NTuple_1Ply` (10,290 $D_4 \times S_4$ weights, 240k TC eps) | 67.70% | [64.74%, 70.53%] | 317.6 | 762.7 (596) | 0.223 |
| **Gen 2** | `Gen2_CEM_1Ply` (26 features, 35-gen Noisy CEM) | 68.50% | [65.55%, 71.30%] | 324.5 | 794.2 (573) | 0.338 |
| **Gen 5a (Res7)** | `Gen5a_ResNTuple7_1Ply` (34,734 7+6+4 residual weights) | 70.10% | [67.19%, 72.86%] | 323.1 | 884.9 (636) | 0.409 |
| **Gen 4c (1-ply)** | `Gen4c_Hybrid_1Ply` (`6.0 * V_NTuple + 1.0 * V_CEM`) | 79.00% | [76.37%, 81.41%] | 339.7 | 1,186.0 (890) | 0.376 |
| **Gen 5b (Res7)** | `Gen5b_ResNTuple7_Expectimax2` | 87.00% | [84.77%, 88.94%] | 349.8 | 2,020.9 (1,472) | 165.9 |
| **Gen 3b** | `Gen3b_Expectimax2_CEM2` (Beam-8 2-ply CEM refined) | 87.50% | [85.31%, 89.41%] | 350.4 | 1,880.1 (1,402) | 119.2 |
| **Gen 4b** | `Gen4b_NTuple_Expectimax2` (pure N-tuple, exact 2-ply) | 88.30% | [86.16%, 90.15%] | 352.3 | 1,912.0 (1,164) | 97.8 |
| **Gen 3a** | `Gen3a_Expectimax2_from_CEM1` (CEM-1Ply weights, exact 2-ply) | 88.70% | [86.59%, 90.52%] | 354.1 | 2,198.2 (1,662) | 107.6 |
| **Gen 4c (Champ)** | **`Gen4c_Hybrid_Expectimax2`** (`nt_scale=6.0, cem_scale=1.0`) | **91.90%** | **[90.04%, 93.44%]** | **357.7** | **2,882.5 (2,099)** | **163.8** *(cached)* |
| **Gen 5c** | `Gen5c_Consistent3Ply` (`total_slots <= 12`, $K_1=4, K_2=2$) | 91.70% | [89.83%, 93.25%] | 358.1 | — | 219.1 |
| **Gen 5d** | `Gen5d_EndgameRollout` (`rem <= 24`, 128 CRN rollouts) | 91.60% | [89.72%, 93.16%] | 357.5 | 2,860.7 (2,099) | 276.2 |

### Final Disjoint Held-Out Validation (`seed_base = 500,000`, `Gen4c_Hybrid_Expectimax2`)

* **`restart` mode (`N = 3,000`):** **90.63%** `[89.54%, 91.62%]` (2,719 / 3,000 wins, `MeanCleared = 355.6`, `183.5 ms/game`)
* **`initial` tutorial mode (`N = 1,000`):** **90.20%** `[88.20%, 91.89%]` (902 / 1,000 wins, `MeanCleared = 355.3`, `186.6 ms/game`)
* **Endless (`N = 300`, `target = 100,000`):** Mean **2,849.2**, Median **1,983**, P90 **6,147**, Max **20,542** (`Win736 = 78.0%`, `Win1472 = 61.3%`)

*(Note: Endless mean/median columns in the dev table used `N = 1,000` for fast 1-ply policies and `N = 200` for 2-ply/Gen 5 policies; full data is in [results.json](results.json).)*

---

## 8 Rules for Human Players

Derived from our learned CEM weights ([weights/cem_1ply.json](weights/cem_1ply.json)) and failure diagnostics ([diagnose.py](diagnose.py))—see [HUMAN_STRATEGY.md](HUMAN_STRATEGY.md) for full details:

1. **Keep live 2-in-a-row threats open across 3–4 colors simultaneously:** `clearable_next_frac` (`+45.84`) and `colors_with_live_twos` (`+10.40`) are the single highest-impact signals—build reachable `XX_` / `X_X` setups so almost any incoming domino clears immediately.
2. **Never strand isolated 1×1 empty cells or 1-neighbor dead-end pockets:** With no gravity, trapped 1×1 holes (`isolated_empties: -7.07`, `deg1_empties: -5.43`) stay permanently unusable until a neighbor clears.
3. **Keep lines color-pure and avoid mismatched neighbors:** Avoid orthogonal mismatches (`diff_adj: -7.60`) and lines holding 3+ distinct colors (`polluted_lines: -3.42`); cluster matching colors together (`same_adj: +2.15`, `clean_lines: +1.08`).
4. **Watch checkerboard parity in every open pocket:** Each 1×2 domino covers 1 light and 1 dark square. Odd-sized or parity-skewed regions (`comp_parity_waste`) guarantee unfillable cells.
5. **Build horizontal + vertical intersection threats:** Aligning orthogonal `XX` lines onto a shared gap (`intersections: +5.99`) produces 5-chicken clears that rapidly open space.
6. **Play actively through the center 4×4, not just the corners:** Contrary to naive intuition, `center_filled` (`+4.47`) is positive—center tiles have 4 neighbors and stay clearable, whereas corner junk easily deadlocks.
7. **Preserve 2×2 empty blocks & use the auto-flip rule:** Open 2×2 squares (`empty_2x2: +1.17`) accept either orientation; on tight boards, remember the game auto-flips a domino if zero slots exist in its drawn orientation.
8. **Switch to survival clearing below ~10–12 valid slots:** In [diagnose.py](diagnose.py), **27.4%** of losses happened at `>= 300` chickens cleared, and 5 moves before death boards averaged `10.88` empty cells and `6.48` valid domino slots—prioritize clearing to reconnect space and unlock dead 2-in-a-row threats.

---

## Build, Test & Reproduce

Requires `clang`, Python 3 (`numpy`, `matplotlib`).

```bash
# Compile C shared libraries and run unit + 200-game differential fuzz tests
make test

# Train Noisy CEM (Gen 2) and Canonical N-Tuple TD/TC (Gen 4)
python3 train_cem.py
python3 train_ntuple.py

# Failure diagnostics and Gen 5 / Final validation + progression.png
python3 diagnose.py
python3 run_gen5.py --stage all
MPLCONFIGDIR=/tmp/matplotlib python3 validate_and_plot.py --part all
```

### Repository Structure
* [game.py](game.py) — Pure-Python reference simulator matching `368chickens.com`
* [engine.c](engine.c) — Fast bitboard/bitmask C engine, 26-feature extractor, 1-ply & cached exact 2-ply Expectimax
* [test_simulator.py](test_simulator.py) — Unit tests + 200-game differential fuzz verification (`game.py` vs `libengine.so`)
* [solvers.py](solvers.py), [benchmark.py](benchmark.py) — Python `ctypes` bindings, Wilson 95% CI, and benchmark runner
* [train_cem.py](train_cem.py), [run_gen3.py](run_gen3.py) — Noisy CEM training (`weights/cem_1ply.json`, `weights/cem_2ply.json`)
* [ntuple.c](ntuple.c), [train_ntuple.py](train_ntuple.py) — $D_4 \times S_4$ Canonical N-Tuple TD(0)/TC training (`weights/ntuple_tc.npy`)
* [ntuple_res.c](ntuple_res.c), [train_res_ntuple.py](train_res_ntuple.py) — Residual 7+6+4-tuple TD/TC experiments (`weights/res_ntuple7.npy`)
* [gen5.c](gen5.c), [run_gen5.py](run_gen5.py), [diagnose.py](diagnose.py) — Failure diagnostics, adaptive 3-ply Expectimax, and CRN endgame rollouts
* [validate_and_plot.py](validate_and_plot.py), [results.json](results.json), [progression.png](progression.png) — Final validation and plotting
* [HUMAN_STRATEGY.md](HUMAN_STRATEGY.md) — Standalone human strategy guide

---

## References

*(Bibliographic details and DOIs verified via literature search in this session; live Crossref/NCBI API auditing could not be run inside the offline execution environment.)*

1. Szita, I., & Lőrincz, A. (2006). Learning Tetris Using the Noisy Cross-Entropy Method. *Neural Computation*, 18(12), 2936–2941. DOI: [10.1162/neco.2006.18.12.2936](https://doi.org/10.1162/neco.2006.18.12.2936)
2. Thiery, C., & Scherrer, B. (2009). Improvements on Learning Tetris with Cross Entropy. *ICGA Journal*, 32(1), 23–33. DOI: [10.3233/ICG-2009-32104](https://doi.org/10.3233/ICG-2009-32104)
3. Szubert, M., & Jaśkowski, W. (2014). Temporal Difference Learning of N-Tuple Networks for the Game 2048. *IEEE Conference on Computational Intelligence and Games (CIG)*, 1–8. DOI: [10.1109/CIG.2014.6932907](https://doi.org/10.1109/CIG.2014.6932907)
4. Jaśkowski, W. (2018). Mastering 2048 With Delayed Temporal Coherence Learning, Multistage Weight Promotion, Redundant Encoding, and Carousel Shaping. *IEEE Transactions on Games*, 10(1), 3–14. DOI: [10.1109/TCIAIG.2017.2651887](https://doi.org/10.1109/TCIAIG.2017.2651887)
5. Ballard, B. W. (1983). The \*-minimax search procedure for trees containing chance nodes. *Artificial Intelligence*, 21(3), 327–350. DOI: [10.1016/s0004-3702(83)80015-0](https://doi.org/10.1016/s0004-3702(83)80015-0)
6. Hauk, T., Buro, M., & Schaeffer, J. (2004). \*-Minimax Performance in Backgammon. *Computers and Games (CG 2004)*, LNCS, Springer. DOI: [10.1007/11674399_4](https://doi.org/10.1007/11674399_4)
7. Schadd, M. P. D., Winands, M. H. M., van den Herik, H. J., Chaslot, G. M. J.-B., & Uiterwijk, J. W. H. M. (2008). Single-Player Monte-Carlo Tree Search. *Computers and Games (CG 2008)*, LNCS vol. 5131, 1–12. DOI: [10.1007/978-3-540-87608-3_1](https://doi.org/10.1007/978-3-540-87608-3_1)
