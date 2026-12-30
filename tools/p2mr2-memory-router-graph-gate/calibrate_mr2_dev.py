#!/usr/bin/env python3
"""P2-MR2 DEV calibration: derive frozen SoftMargin threshold from DEV only."""
import json, sys

MARGINS = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 1.00]
ARM_BY_MARGIN = {m: f"M-MR2-Soft-{m:.2f}" for m in MARGINS}
ARM_BY_MARGIN[2.0] = "M-MR2-Bfs-Gate2"  # hard endpoint gate == conservative 2.0

def summarize(payload, arm):
    ans = {a["arm"]: a for a in payload["combined"]["answerable"]}[arm]
    abst = {a["arm"]: a for a in payload["combined"]["abstain"]}[arm]
    total_n = ans["n"] + abst["n"]
    total_false = ans["false_answer"] + abst["false_answer"]
    return {
        "answerable_success": ans["success"], "answerable_n": ans["n"],
        "answerable_abstain": ans["abstain"], "answerable_false": ans["false_answer"],
        "abstain_families_success": abst["success"], "abstain_families_abstain": abst["abstain"],
        "abstain_families_false": abst["false_answer"], "abstain_families_n": abst["n"],
        "all_false": total_false, "all_n": total_n,
        "all_false_rate": total_false / total_n if total_n else 0.0,
        "mean_tokens_answerable": ans["mean_tokens"],
        "budget_ok_all_answerable": ans["budget_ok_all"],
        "budget_ok_all_abstain": abst["budget_ok_all"],
    }

def main():
    mr1 = json.load(open(sys.argv[1]))
    mr2 = json.load(open(sys.argv[2]))
    grid = []
    for m in MARGINS + [2.0]:
        arm = ARM_BY_MARGIN[m]
        s1 = summarize(mr1, arm); s2 = summarize(mr2, arm)
        grid.append({
            "margin": m, "arm": arm,
            "mr1_dev": s1, "mr2_dev": s2,
            "dev_all_false_rate": (s1["all_false"] + s2["all_false"]) /
                                  max(1, s1["all_n"] + s2["all_n"]),
            "dev_answerable_success": s1["answerable_success"] + s2["answerable_success"],
            "dev_all_false": s1["all_false"] + s2["all_false"],
        })
    eligible = [g for g in grid if g["dev_all_false_rate"] <= 0.05]
    # rule: max answerable success, then min total false, then largest margin
    chosen = max(eligible, key=lambda g: (g["dev_answerable_success"],
                                          -g["dev_all_false"], g["margin"]))
    out = {
        "schema": "cyber.nextgen.p2mr2_dev_calibration.v1",
        "selection_rule": "false_rate_all_dev <= 0.05; maximize answerable_success; minimize all_false; largest margin",
        "grid": grid,
        "eligible_margins": [g["margin"] for g in eligible],
        "chosen_margin": chosen["margin"],
        "chosen_arm": chosen["arm"],
        "chosen_dev_summary": chosen,
        "note": "DEV only; CONFIRM not consulted. Hard margin 2.0 represented by primary M-MR2-Bfs-Gate2.",
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    with open(sys.argv[3], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True); f.write("\n")

if __name__ == "__main__":
    main()
