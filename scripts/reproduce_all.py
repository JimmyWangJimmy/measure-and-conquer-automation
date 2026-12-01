#!/usr/bin/env python3
"""One-command full reproduction pipeline for all regression tests, anchors,
optimizations, KKT dual certificates, soundness audits, multi-start stability
benchmarks, and publication figures/tables reported in the paper.

Usage:
    python3 scripts/reproduce_all.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "results" / "full_reproduction.log"


def run_step(title: str, cmd: list[str], log_lines: list[str]) -> None:
    banner = f"\n{'=' * 72}\n[STEP] {title}\n[CMD ] {' '.join(cmd)}\n{'=' * 72}"
    print(banner, flush=True)
    log_lines.append(banner)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
        log_lines.append(proc.stdout)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
        log_lines.append("[STDERR]\n" + proc.stderr)
    status = f"[DONE] {title} | exit={proc.returncode} | elapsed={dt:.2f}s"
    print(status, flush=True)
    log_lines.append(status)
    if proc.returncode != 0:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        raise SystemExit(proc.returncode)


def main() -> int:
    t_total = time.perf_counter()
    py = sys.executable
    log_lines: list[str] = [f"Reproduce-All Pipeline | Python: {py}"]

    run_step("1/4 Regression & Soundness Unit Tests", [py, "-m", "unittest", "discover", "-s", "tests", "-v"], log_lines)
    run_step("2/4 Published FGK Anchor Verification", [py, "scripts/verify_anchors.py"], log_lines)
    run_step("3/4 Automated Optimization, KKT Certification & Stability Suite", [py, "scripts/run_experiments.py"], log_lines)
    run_step("4/4 Publication Figures & Summary Tables", [py, "scripts/generate_figures_tables.py"], log_lines)

    total_msg = f"\nALL STEPS PASSED CLEANLY in {time.perf_counter() - t_total:.2f}s."
    print(total_msg, flush=True)
    log_lines.append(total_msg)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
