#!/usr/bin/env python3
"""P2-MR3 DEV-only calibration: choose conflict-penalty from frozen grid.
Reads DEV payload only; writes frozen_calibration.json before CONFIRM."""
import argparse, json, os

GRID = ["M-MR3-Calib-P0.00", "M-MR3-Calib-P0.10", "M-MR3-Calib-P0.25",
        "M-MR3-Calib-P0.50", "M-MR3-Calib-P1.00", "M-MR3-Calib-P2.00"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = json.load(open(args.dev))
    arms = dev["arms"]
    ans_fams = dev["combined"]["answerable_families"]
    abst_fams = dev["combined"]["abstain_families"]
    comb_ans = {a["arm"]: a for a in dev["combined"]["answerable"]}
    comb_abst = {a["arm"]: a for a in dev["combined"]["abstain"]}
    grid = []
    for name in GRID:
        if name not in arms:
            raise RuntimeError("missing grid arm " + name)
        a = comb_ans[name]; b = comb_abst[name]
        entry = {
            "arm": name, "penalty": float(name.rsplit("P", 1)[1]),
            "answerable_n": a["n"], "answerable_success": a["success"],
            "answerable_false": a["false_answer"],
            "abstain_n": b["n"], "abstain_abstain": b["abstain"],
            "abstain_false": b["false_answer"],
            "answerable_success_rate": a["success_rate"],
            "abstain_rate": b["abstain_rate"],
            "hint_exact_rate": b["hint_exact_rate"],
            "mean_tokens_answerable": a["mean_tokens"],
            "mean_evals_answerable": a["mean_evals"],
        }
        grid.append(entry)
    min_false = min(g["abstain_false"] + g["answerable_false"] for g in grid)
    elig = [g for g in grid if (g["abstain_false"] + g["answerable_false"]) == min_false]
    max_succ = max(g["answerable_success"] for g in elig)
    elig = [g for g in elig if g["answerable_success"] == max_succ]
    # tie-break largest penalty (most conservative clean-path avoidance)
    chosen = max(elig, key=lambda g: g["penalty"])
    out = {
        "schema": "cyber.nextgen.p2mr3_dev_calibration.v1",
        "note": "DEV only; CONFIRM not consulted. Grid arms are exact BfsDpClean with each penalty. Selection: min total false; max answerable success; largest penalty tie-break. Primary on CONFIRM uses chosen penalty via --primary-penalty.",
        "grid": grid,
        "min_total_false": min_false,
        "max_answerable_success_among_eligible": max_succ,
        "chosen_arm": chosen["arm"],
        "chosen_penalty": chosen["penalty"],
        "chosen_dev_summary": chosen,
        "answerable_families": ans_fams,
        "abstain_families": abst_fams,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True); f.write("\n")
    print(json.dumps({"chosen_arm": out["chosen_arm"], "chosen_penalty": out["chosen_penalty"],
                      "grid": grid}, indent=2))

if __name__ == "__main__":
    main()
