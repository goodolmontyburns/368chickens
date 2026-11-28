# How to Win *368 Chickens*: 8 Rules Learned from Optimization & Search

These 8 practical rules are distilled from our **Noisy Cross-Entropy Method (CEM)** feature weights ([weights/cem_1ply.json](weights/cem_1ply.json)), **Canonical N-Tuple TD/TC** self-play policies, and failure diagnostics across 1,000+ simulated games ([diagnose.py](diagnose.py)). Together, these principles take a human-speed 1-ply decision rule from **6.10%** win rate to **68.50%** (and **90.63%** when paired with 2-ply lookahead).

---

### 1. Keep Live 2-in-a-Row Threats Open Across Multiple Colors (Most Important Rule)
* **Quantitative signal:** `clearable_next_frac` (`+45.84`) and `colors_with_live_twos` (`+10.40`) were the strongest learned positive weights in the entire CEM model, alongside `live_twos` (`+9.81`).
* **What to do:** Never dump an unwanted color in a random dead corner just to get rid of it. Instead, aim to maintain **reachable 2-in-a-row setups (`XX_` or `X_X`) in 3 or all 4 chicken types simultaneously**, where the missing third square still has at least one empty neighbor (so a domino can actually land on it). When 3–4 colors have live threats, nearly every random domino you draw clears immediately instead of adding clutter.

### 2. Never Strand Isolated 1×1 Holes or Dead-End Pockets
* **Quantitative signal:** `isolated_empties` (`-7.07`), `isolated_sq` (`-1.30`), and `deg1_empties` (`-5.43`) carry heavy penalties. Remember: **there is no gravity**—a trapped 1×1 empty square can *never* accept a 1×2 domino unless you clear one of its four surrounding neighbors.
* **What to do:** Before placing a domino, check whether it cuts off a neighboring empty square to 0 empty neighbors (completely dead) or 1 empty neighbor (a fragile dead-end that dictates the exact orientation of any future piece).

### 3. Keep Lines Color-Pure and Avoid Mismatched Neighbors
* **Quantitative signal:** `diff_adj` (orthogonally adjacent mismatched chickens: `-7.60`) and `polluted_lines` (rows/columns containing 3–4 distinct colors: `-3.42`) are strongly penalized, while `same_adj` (`+2.15`) and `clean_lines` (`+1.08`) are rewarded.
* **What to do:** When you cannot make an immediate clear, place each chicken **adjacent to matching chickens** (building `XX` pairs or `X_X` gaps) rather than next to different types. Avoid putting 3 different colors in the same row or column—once a 6-cell line holds 3–4 different colors, you lose almost all ways to complete a straight 3-in-a-row along it.

### 4. Watch Checkerboard Parity in Every Empty Region
* **Quantitative signal:** `parity_imbalance` (`-2.22`) and `comp_parity_waste` (`-0.79`). In lost games, `comp_parity_waste` averaged **3.98** wasted squares five moves before death and **4.70** at death.
* **What to do:** Every 1×2 domino covers **1 light square and 1 dark square** on a checkerboard. Any disconnected open pocket with an odd number of squares—or an excess of one checkerboard color (e.g., an L-tromino of 3 squares or a 3×3-minus-corner)—mathematically guarantees at least `|light - dark|` squares cannot be tiled until you clear a bordering tile. Prefer compact, even-parity open regions (2×2, 2×3, 1×4).

### 5. Build Horizontal + Vertical Crossings for 5-Chicken Clears
* **Quantitative signal:** `intersections` (`+5.99`).
* **What to do:** When setting up two matching chickens horizontally (`XX_`), try to align a vertical `XX` column pointing into that same empty square. Dropping one matching chicken into the intersection clears **5 chickens at once** (opening a huge hole in the board while decrementing 5 toward 368).

### 6. Work Through the Center, Not Just the Corners
* **Quantitative signal:** `center_filled` (`+4.47`)—surprisingly, CEM learned a *positive* weight for active play in the inner 4×4!
* **What to do:** Intuitive human advice often says "hide junk in the corners." In *368 Chickens*, junk in a corner only has 2 orthogonal neighbors, making it hard to ever clear once trapped. Keeping setups active near the center gives every tile 4 orthogonal avenues to form lines and intersections—just be sure not to clog the center with mismatched colors.

### 7. Preserve 2×2 Open Blocks & Use the Auto-Flip Rule Strategically
* **Quantitative signal:** `empty_2x2` (`+1.17`) and `total_slots_inv` (`-10.00`).
* **What to do:** A 2×2 empty block accepts *both* horizontal and vertical dominoes. Also know the hidden source-code rule: **if zero placements exist in the piece's drawn orientation, the game automatically flips your piece to the other orientation**. On a cramped board, intentionally closing the last slot in one orientation doesn't kill you as long as the other orientation still has room—and can occasionally rescue an otherwise unplaceable color order.

### 8. Respect the Crisis Threshold (~10–12 Open Domino Slots) & Endgame Discipline
* **Quantitative signal:** In our 1,000-game failure diagnostics ([diagnose.py](diagnose.py)), **27.4% of all losses** happened late (`>= 300` chickens already rescued), and 5 moves before death boards averaged `10.88` empty cells, only **`6.48` total valid domino placements**, and `1.73` "dead twos" (2-in-a-row threats blocked by an isolated gap).
* **What to do:** When open domino placements drop below ~10–12, stop greedy long-term setup building and prioritize:
  1. Clearing *any* line that reconnects trapped empty pockets or revives a dead 2-in-a-row threat.
  2. Avoiding moves that drop valid horizontal or vertical slots to 0–2.
  3. In the final ~24 chickens, focus strictly on immediate safe clears rather than maximizing board score.
