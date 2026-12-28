#!/usr/bin/env python3
"""Reproduce the comparison of parameter sources (fixed, feedback, language
model): Table 6 of the paper.

    python reproduce_llm.py --model models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
    python reproduce_llm.py --no-llm                      # fixed and feedback arms only
    python reproduce_llm.py --model ... --scenarios goma_calme --reps 1 --cadence 60

Every arm is confined to gamma in [0.2, 5.0]. The model runs locally through
llama-cpp-python; no API key is needed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

from sgfab_sim.agentic import AgenticFixedPolicy, AgenticPolicy
from sgfab_sim.engine import simulate
from sgfab_sim.llm_local import AgenticLocalLLMPolicy
from sgfab_sim.scenarios import SCENARIOS
from sgfab_sim.traces import generate_day_trace
from v2_harness import ligne

ROOT = Path(__file__).resolve().parent
SCEN = ["goma_calme", "goma_baseline", "goma_exponential", "goma_heterogene", "goma_jour_paie"]
GAMMAS = [0.2, 0.6, 1.0, 1.6, 2.2, 3.0, 4.0, 5.0]
WIDE = (0.2, 5.0)


def report(d):
    for s, x in d.groupby("scen", sort=False):
        y = x.pivot(index="rep", columns="bras", values="ede")
        best = y[[f"fixe_{g}" for g in GAMMAS]].mean().idxmax()
        print(f"\n{s}: best constant is {best}")
        for b in dict.fromkeys(["fixe_1.6", best, "FB-large", "LLM-60", "LLM-10"]):
            if b not in y:
                continue
            line = f"  {b:9s} {y[b].mean():.3f}"
            if "LLM-10" in y and b != "LLM-10" and len(y) > 1:
                diff = y["LLM-10"] - y[b]
                h = stats.t.ppf(.975, len(diff) - 1) * diff.sem()
                line += (f"   LLM-10 minus this: {diff.mean():+.4f} "
                         f"[{diff.mean() - h:+.4f}, {diff.mean() + h:+.4f}]"
                         f"  p = {stats.ttest_1samp(diff, 0).pvalue:.2g}")
            print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="path to the first GGUF file")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--scenarios", nargs="+", default=SCEN, choices=SCEN)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--cadence", nargs="+", type=int, default=[60, 10], choices=[60, 10],
                    help="minutes between two decisions: 60 = 8 per day, 10 = 48 per day")
    ap.add_argument("--seed", type=int, default=20260923, help="seed of the first day")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "llm")
    a = ap.parse_args()
    if not a.no_llm and not (a.model and Path(a.model).is_file()):
        ap.error("--model must point to the GGUF file (or use --no-llm)")
    a.out.mkdir(parents=True, exist_ok=True)
    for old in ("cycles_local.jsonl", "requetes_local.jsonl"):
        if not a.no_llm and (a.out / old).exists():
            ap.error(f"{a.out / old} already exists; choose another --out")
    rows = []
    for name in a.scenarios:
        s = SCENARIOS[name]
        for rep in range(a.reps):
            tr = generate_day_trace(s, seed=a.seed + rep)
            arms = [(f"fixe_{g}", AgenticFixedPolicy(gamma0=g, gamma_bounds=(g, g))) for g in GAMMAS]
            arms.append(("FB-large", AgenticPolicy(gamma_bounds=WIDE)))
            if not a.no_llm:
                arms += [(f"LLM-{c}", AgenticLocalLLMPolicy(
                    a.model, llm_period_min=float(c), gamma_bounds=WIDE,
                    etiquette=f"LLM-{c}-{name}-{rep:02d}")) for c in a.cadence]
            for b, pol in arms:
                rows.append({**ligne(simulate(tr, pol, s)), "bras": b, "scen": name, "rep": rep})
                if b.startswith("LLM"):
                    t = pol.strategist.resume_telemetrie()
                    if t["n_requetes"] == 0:
                        raise SystemExit("The model returned no answer: "
                                         + str(pol.strategist.cycles[0].get("echec")))
                    pol.strategist.sauver(a.out)
                    print(f"  {name} day {rep} {b}: {t['n_decisions']} decisions, "
                          f"{t['latence_totale_s']:.0f} s", flush=True)
        pd.DataFrame(rows).to_csv(a.out / "comparison.csv", index=False)
    report(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
