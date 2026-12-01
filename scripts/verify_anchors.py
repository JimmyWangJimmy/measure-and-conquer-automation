"""Verify all four published FGK SODA 2006 and JACM 2009 anchors as correctness benchmarks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fgk_jacm2009 import (
    JACM09_THM4_WEIGHTS,
    JACM09_THM5_WEIGHTS,
    FGKJacm2009DegreeAnalyzer,
)
from src.fgk_soda2006 import (
    SODA06_THM41_WEIGHTS,
    SODA06_THM42_WEIGHTS,
    FGKSoda2006DegreeAnalyzer,
)


def run_anchor_verification() -> dict:
    anchors = [
        ("SODA2006_Thm4.1", FGKSoda2006DegreeAnalyzer(D=7, refined=False), SODA06_THM41_WEIGHTS, 0.298),
        ("SODA2006_Thm4.2", FGKSoda2006DegreeAnalyzer(D=7, refined=True), SODA06_THM42_WEIGHTS, 0.288),
        ("JACM2009_Thm4", FGKJacm2009DegreeAnalyzer(D=7, refined=False), JACM09_THM4_WEIGHTS, 0.295),
        ("JACM2009_Thm5", FGKJacm2009DegreeAnalyzer(D=7, refined=True), JACM09_THM5_WEIGHTS, 0.287),
    ]
    output = {}
    print("=== Anchor Verification Against Published FGK Benchmarks ===")
    for name, analyzer, weights, pub_exp in anchors:
        rep = analyzer.evaluate_full(np.array(weights, dtype=float), top_k=10)
        pub_base = 2.0 ** pub_exp
        passed = rep.sound and (rep.max_exponent <= pub_exp)
        if not passed:
            raise RuntimeError(f"ANCHOR FAILED for {name}: sound={rep.sound}, exp={rep.max_exponent} > {pub_exp}")
        output[name] = {
            "published_weights": list(weights),
            "published_exponent_upper": pub_exp,
            "published_base_upper": pub_base,
            "verified_sound": rep.sound,
            "verified_base": rep.max_base,
            "verified_exponent": rep.max_exponent,
            "num_recurrences_checked": rep.num_recurrences,
            "worst_recurrence": {
                "label": rep.worst_recurrence.label,
                "dk_out": rep.worst_recurrence.dk_out,
                "dk_in": rep.worst_recurrence.dk_in,
                "base": rep.worst_recurrence.base,
                "exponent": rep.worst_recurrence.exponent,
            },
            "top_5_recurrences": [
                {
                    "label": r.label,
                    "dk_out": r.dk_out,
                    "dk_in": r.dk_in,
                    "base": r.base,
                    "exponent": r.exponent,
                }
                for r in rep.top_recurrences[:5]
            ],
        }
        print(
            f"[PASS] {name:16s} | published <= 2^{pub_exp:.3f} ({pub_base:.6f}) | "
            f"exact = 2^{rep.max_exponent:.8f} ({rep.max_base:.8f}) | "
            f"recs={rep.num_recurrences} | worst={rep.worst_recurrence.label}"
        )

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "anchors.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    return output


if __name__ == "__main__":
    run_anchor_verification()
