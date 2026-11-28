"""Step 7: High-N disjoint held-out validation, tutorial-mode comparison, endless stats, and progression.png."""

from __future__ import annotations

import json
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import RESULTS_PATH, load_results
from run_gen5 import (
    G5_ADAPTIVE_3PLY,
    G5_CRISIS_ROLLOUT,
    G5_HYBRID_2PLY,
    eval_gen5,
    load_gen5_lib,
)


WEIGHTS_DIR = Path(__file__).parent / "weights"
VAL_SEED_BASE = 500_000


def select_champion_config(runs_by_name: dict):
    candidates = [
        ("Gen4c_Hybrid_Expectimax2", G5_HYBRID_2PLY, dict(trig_slots=16, trig_empty=16, trig_rem=40, top_k=4, n_rollouts=64, horizon=50, use_hybrid_base=1, use_3ply_too=0)),
        ("Gen5c_Consistent3Ply", G5_ADAPTIVE_3PLY, dict(trig_slots=12, trig_empty=-1, trig_rem=-1, top_k=4, n_rollouts=0, horizon=0, use_hybrid_base=1, use_3ply_too=0)),
        ("Gen5d_EndgameRollout", G5_CRISIS_ROLLOUT, dict(trig_slots=-1, trig_empty=-1, trig_rem=24, top_k=4, n_rollouts=128, horizon=40, use_hybrid_base=1, use_3ply_too=0)),
    ]
    best = None
    best_wr = -1.0
    for name, mode_id, kw in candidates:
        if name in runs_by_name:
            wr = runs_by_name[name]["win_rate"]
            if wr > best_wr:
                best_wr = wr
                best = (name, mode_id, kw)
    assert best is not None
    return best


def make_plot(data: dict) -> None:
    runs_by_name = {r["name"]: r for r in data["runs"]}

    ordered_labels = [
        ("Gen0_Random", "Gen 0\nRandom"),
        ("Gen0_Greedy", "Gen 0\nGreedy"),
        ("Gen1_Heuristic_1Ply", "Gen 1\nHeuristic\n(1-ply)"),
        ("Gen4a_NTuple_1Ply", "Gen 4a\nN-Tuple\n(1-ply)"),
        ("Gen2_CEM_1Ply", "Gen 2\nNoisy CEM\n(1-ply)"),
        ("Gen4c_Hybrid_1Ply", "Gen 4c\nHybrid\n(1-ply)"),
        ("Gen4b_NTuple_Expectimax2", "Gen 4b\nN-Tuple\n(2-ply)"),
        ("Gen3a_Expectimax2_from_CEM1", "Gen 3a\nCEM\n(2-ply)"),
        ("Gen4c_Hybrid_Expectimax2", "Gen 4c\nHybrid\n(2-ply)"),
        ("Gen5c_Consistent3Ply", "Gen 5c\nAdaptive\n3-ply"),
        ("Gen5d_EndgameRollout", "Gen 5d\nEndgame\nRollout"),
    ]

    entries = [(lbl, runs_by_name[key]) for key, lbl in ordered_labels if key in runs_by_name]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    x = np.arange(len(entries))
    wrs = np.array([e["win_rate"] * 100.0 for _, e in entries])
    lo_err = np.array([max(0.0, (e["win_rate"] - e["ci_95_low"]) * 100.0) for _, e in entries])
    hi_err = np.array([max(0.0, (e["ci_95_high"] - e["win_rate"]) * 100.0) for _, e in entries])
    labels = [lbl for lbl, _ in entries]

    colors = ["#9aa0a6" if "Gen 0" in l or "Gen 1" in l else "#4e79a7" if "1-ply" in l else "#2b5c8f" for l in labels]
    bars = ax1.bar(x, wrs, color=colors, width=0.64, edgecolor="#333333", linewidth=0.5, zorder=3)
    ax1.errorbar(x, wrs, yerr=[lo_err, hi_err], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=4)

    for b, wr in zip(bars, wrs):
        ax1.text(b.get_x() + b.get_width() / 2, wr + 2.2, f"{wr:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#222222")

    if "final_validation" in data and "restart_3000" in data["final_validation"]:
        fv = data["final_validation"]["restart_3000"]
        ax1.axhline(fv["win_rate"] * 100.0, color="#b03a2e", linestyle="--", linewidth=1.1, alpha=0.8,
                    label=f"Champion Held-Out N=3,000: {fv['win_rate']*100:.2f}%")
        ax1.legend(loc="upper left", frameon=True, facecolor="#f9f9f9", edgecolor="#dddddd", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Win Rate at 368 Chickens (%)", fontsize=10)
    ax1.set_title("368 Chickens Win Rate Progression (N = 1,000, 95% Wilson CI)", fontsize=11, pad=10)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Endless mean & median
    end_entries = [(lbl, e) for lbl, e in entries if "endless_mean_cleared" in e]
    xe = np.arange(len(end_entries))
    means = [e["endless_mean_cleared"] for _, e in end_entries]
    meds = [e["endless_median_cleared"] for _, e in end_entries]
    elabels = [lbl for lbl, _ in end_entries]

    w = 0.36
    b1 = ax2.bar(xe - w / 2, means, width=w, label="Endless Mean", color="#4e79a7", edgecolor="#333333", linewidth=0.5, zorder=3)
    b2 = ax2.bar(xe + w / 2, meds, width=w, label="Endless Median", color="#a0cbe8", edgecolor="#333333", linewidth=0.5, zorder=3)
    ax2.axhline(368, color="#555555", linestyle="--", linewidth=1.0, alpha=0.8, label="368 Win Target")
    ax2.axhline(736, color="#888888", linestyle=":", linewidth=1.0, alpha=0.8, label="736 Doubled Level")

    for b, v in zip(b1, means):
        ax2.text(b.get_x() + b.get_width() / 2, v + 45, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color="#222222")

    ax2.set_xticks(xe)
    ax2.set_xticklabels(elabels, fontsize=8)
    ax2.set_ylabel("Chickens Cleared (Uncapped Endless)", fontsize=10)
    ax2.set_title("Endless Survival Progression (Mean & Median)", fontsize=11, pad=10)
    ax2.set_ylim(0, max(means) * 1.16)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax2.legend(loc="upper left", frameon=True, facecolor="#f9f9f9", edgecolor="#dddddd", fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_img = Path(__file__).parent / "progression.png"
    plt.savefig(out_img, dpi=160)
    plt.close(fig)
    print(f"Saved {out_img}", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["val_restart", "val_rest", "plot_only", "all"], default="all")
    args = parser.parse_args()

    data = load_results()
    runs_by_name = {r["name"]: r for r in data["runs"]}
    champ_name, champ_mode, champ_kw = select_champion_config(runs_by_name)
    if args.part != "plot_only":
        print(f"Selected champion for Step 7 validation: {champ_name} (dev Win368={runs_by_name[champ_name]['win_rate']*100:.2f}%)", flush=True)
        lib = load_gen5_lib()
        nt_w = np.load(WEIGHTS_DIR / "ntuple_tc.npy")
        cem_w = np.array(json.loads((WEIGHTS_DIR / "cem_1ply.json").read_text())["weights"], dtype=np.float64)
        fv = data.get("final_validation", {})
        fv["champion_name"] = champ_name

        if args.part in ("val_restart", "all"):
            r3000 = eval_gen5(
                lib, f"{champ_name}_Val3000_Restart", champ_mode, nt_w, cem_w,
                nt_scale=6.0, cem_scale=1.0,
                n_games=3000, seed_base=VAL_SEED_BASE, mode="restart", target=368,
                also_endless=False, **champ_kw,
            )
            fv["restart_3000"] = r3000
            data["final_validation"] = fv
            RESULTS_PATH.write_text(json.dumps(data, indent=2))

        if args.part in ("val_rest", "all"):
            r1000_init = eval_gen5(
                lib, f"{champ_name}_Val1000_Initial", champ_mode, nt_w, cem_w,
                nt_scale=6.0, cem_scale=1.0,
                n_games=1000, seed_base=VAL_SEED_BASE, mode="initial", target=368,
                also_endless=False, **champ_kw,
            )
            r300_end = {
                "name": f"{champ_name}_Val300_Endless",
                "n_games": 300,
                "mode": "restart",
                "target": 100_000,
            }
            import ctypes, time
            es = np.arange(VAL_SEED_BASE, VAL_SEED_BASE + 300, dtype=np.uint64)
            ec = np.zeros(300, dtype=np.int32)
            em = np.zeros(300, dtype=np.int32)
            ew = np.zeros(300, dtype=np.uint8)
            t_end = time.perf_counter()
            lib.gen5_eval_batch(
                champ_mode, 0, 100_000, 0.99, 6.0, 1.0,
                nt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                cem_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                champ_kw["trig_slots"], champ_kw["trig_empty"], champ_kw["trig_rem"],
                champ_kw["top_k"], champ_kw["n_rollouts"], champ_kw["horizon"],
                champ_kw["use_hybrid_base"], champ_kw["use_3ply_too"],
                es.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                300, 16,
                ec.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                em.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ew.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            dt_end = time.perf_counter() - t_end
            r300_end["endless_n"] = 300
            r300_end["endless_mean_cleared"] = float(ec.mean())
            r300_end["endless_median_cleared"] = float(np.median(ec))
            r300_end["endless_p90_cleared"] = float(np.percentile(ec, 90))
            r300_end["endless_max_cleared"] = int(ec.max())
            r300_end["endless_win_736_rate"] = float((ec >= 736).mean())
            r300_end["endless_win_1472_rate"] = float((ec >= 1472).mean())
            r300_end["mean_moves"] = float(em.mean())
            r300_end["elapsed_sec"] = dt_end
            print(
                f"[{r300_end['name']}] N=300 (restart, endless) | "
                f"Mean: {r300_end['endless_mean_cleared']:.1f} | Med: {r300_end['endless_median_cleared']:.0f} | "
                f"P90: {r300_end['endless_p90_cleared']:.0f} | Max: {r300_end['endless_max_cleared']} | "
                f"Win736: {r300_end['endless_win_736_rate']*100:.1f}% | Win1472: {r300_end['endless_win_1472_rate']*100:.1f}% | "
                f"{dt_end:.1f}s",
                flush=True,
            )
            fv["initial_1000"] = r1000_init
            fv["endless_300"] = r300_end
            data["final_validation"] = fv
            RESULTS_PATH.write_text(json.dumps(data, indent=2))

    if args.part in ("val_rest", "plot_only", "all"):
        make_plot(data)


if __name__ == "__main__":
    main()
