#!/usr/bin/env python3
"""Reproduce the simulation results of the paper (everything except the
language-model comparison, which is in reproduce_llm.py).

    python reproduce.py all                 # every experiment
    python reproduce.py main dose           # selected experiments
    python reproduce.py main --reps 3       # quick trial
    python reproduce.py all --compare DIR   # check against archived CSV files

Each experiment writes one CSV file to results/ (one row per simulated day
and policy) and prints the numbers used in the paper.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from sgfab_sim.agentic import AgenticFixedPolicy, AgenticPolicy
from sgfab_sim.engine import simulate
from sgfab_sim.policies import (FCFSPolicy, PriorityNPPolicy, PriorityPPolicy,
                                SJFPolicy)
from sgfab_sim.rl import RLPolicy
from sgfab_sim.scenarios import (_CAISSIER, _CONSEILLER, _GOMA_SERVICES,
                                 _POLYVALENT, SCENARIOS)
from sgfab_sim.sma import AgenticSMAPolicy
from sgfab_sim.traces import generate_day_trace
from v2_harness import ede, ligne
import v2_harness

ROOT = Path(__file__).resolve().parent
Q_TABLE = ROOT / "data" / "rl_q_table.npy"
HET = "goma_heterogene"
FIVE = ["goma_baseline", "goma_jour_paie", "goma_calme", "goma_exponential", HET]
LABEL = {"goma_baseline": "nominal", "goma_jour_paie": "payday",
         "goma_calme": "slack", "goma_exponential": "exponential",
         HET: "heterogeneous"}


# --------------------------------------------------------------- policies
def mas(**kw):
    """Multi-agent system with the shrunken running-mean estimator."""
    kw.setdefault("estimateur", "corrige")
    return AgenticSMAPolicy(validation_active=False, **kw)


POLICIES = {
    "FCFS": FCFSPolicy, "PR-NP": PriorityNPPolicy, "PR-P": PriorityPPolicy,
    "SJF": SJFPolicy,
    "RL": lambda: RLPolicy(Q=np.load(Q_TABLE), entrainer=False),
    "STATIC": AgenticFixedPolicy, "MAO": AgenticPolicy, "MAS": mas,
}


# -------------------------------------------------------------- scenarios
def _profile(mult: dict, k: float) -> dict:
    """1 + k (m - 1), renormalized to unchanged aggregate capacity."""
    raw = {t: 1.0 + k * (v - 1.0) for t, v in mult.items()}
    base = sum(s.prob * s.mean_min for s in _GOMA_SERVICES)
    cap = sum(s.prob * s.mean_min * raw[s.name] for s in _GOMA_SERVICES)
    return {t: v * base / cap for t, v in raw.items()}


def scen_dose(k: float):
    ca, co = _profile(_CAISSIER, k), _profile(_CONSEILLER, k)
    return dataclasses.replace(SCENARIOS[HET], name=f"k{k}",
                               server_skills=[ca, ca, co, co, _POLYVALENT, _POLYVALENT])


def scen_load(f: float):
    s = SCENARIOS[HET]
    return dataclasses.replace(s, name=f"f{f}", hourly_rates=[r * f for r in s.hourly_rates])


def scen_size(c: int):
    s, n = SCENARIOS[HET], c // 3
    return dataclasses.replace(
        s, name=f"c{c}", n_servers=c, hourly_rates=[r * c / 6 for r in s.hourly_rates],
        server_skills=[_CAISSIER] * n + [_CONSEILLER] * n + [_POLYVALENT] * n)


# ------------------------------------- one replication of each experiment
def rep_main(rep):
    out = []
    for name in FIVE:
        s = SCENARIOS[name]
        tr = generate_day_trace(s, seed=111_000_000 + rep)
        for b, mk in POLICIES.items():
            out.append({**ligne(simulate(tr, mk(), s)), "bras": b, "scen": name, "rep": rep})
    return out


ABLATION = {"MAO": AgenticPolicy,
            "MAS figee k=8": lambda: mas(estimateur="fige", shortlist_k=8),
            "MAS figee k=999": lambda: mas(estimateur="fige", shortlist_k=999),
            "MAS complet k=8": lambda: mas(shortlist_k=8),
            "MAS complet k=999": lambda: mas(shortlist_k=999)}


def rep_ablation(rep):
    out = []
    for name in FIVE:
        s = SCENARIOS[name]
        tr = generate_day_trace(s, seed=111_000_000 + rep)
        for b, mk in ABLATION.items():
            out.append({**ligne(simulate(tr, mk(), s)), "bras": b, "scen": name, "rep": rep})
    return out


def rep_dose(rep):
    out = []
    for k in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        s = scen_dose(k)
        tr = generate_day_trace(s, seed=222_000_000 + rep)
        for b in ("MAO", "MAS"):
            pol = POLICIES[b]()
            res = simulate(tr, pol, s)
            r = {**ligne(res), "bras": b, "k": k, "rep": rep}
            for q in range(4):      # welfare by quarter of the day of arrival
                r[f"ede_q{q + 1}"] = ede([x for x in res.records
                                          if 120 * q <= x.arrival < 120 * (q + 1)])
            if b == "MAS":
                r["n_messages"] = pol.bus.n_messages
                r["n_cfp"] = pol.bus.n_par_performatif.get("CFP", 0)
                r["n_accept"] = pol.bus.n_par_performatif.get("ACCEPT", 0)
            out.append(r)
    return out


def rep_size(rep):
    out = []
    for c in (3, 6, 9, 12):
        s = scen_size(c)
        tr = generate_day_trace(s, seed=333_000_000 + rep)
        for b in ("MAO", "MAS"):
            out.append({**ligne(simulate(tr, POLICIES[b](), s)), "bras": b, "valeur": c, "rep": rep})
    return out


def rep_load(rep):
    out = []
    for f in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3):
        s = scen_load(f)
        tr = generate_day_trace(s, seed=444_000_000 + rep)
        for b in ("FCFS", "PR-NP", "PR-P", "SJF", "STATIC", "MAO", "MAS"):
            out.append({**ligne(simulate(tr, POLICIES[b](), s)), "bras": b, "f": f, "rep": rep})
    return out


def rep_frontier(rep):
    s = SCENARIOS["goma_baseline"]
    tr = generate_day_trace(s, seed=111_000_000 + rep)
    return [{**ligne(simulate(tr, AgenticFixedPolicy(gamma0=g, gamma_bounds=(g, g)), s)),
             "gamma": g, "rep": rep}
            for g in (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2)]


def rep_aversion(rep):
    s, out = SCENARIOS[HET], []
    tr = generate_day_trace(s, seed=666_000_000 + rep)
    for b in ("FCFS", "PR-P", "SJF", "STATIC", "MAO", "MAS"):
        rec = simulate(tr, POLICIES[b](), s).records
        for floor in (0.001, 0.01, 0.05):
            v2_harness.S_MIN = floor
            for e in (0.0, .25, .5, .75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
                out.append(dict(bras=b, rep=rep, eps=e, s_min=floor, ede=ede(rec, e)))
        v2_harness.S_MIN = 0.01
    return out


def rep_kappa(rep):
    out = []
    for name in (HET, "goma_baseline"):
        s = SCENARIOS[name]
        tr = generate_day_trace(s, seed=888_000_000 + rep)
        out.append({**ligne(simulate(tr, AgenticPolicy(), s)),
                    "bras": "MAO", "kappa": np.nan, "scen": name, "rep": rep})
        for k in (0.0, 2.0, 5.0, 10.0, 20.0):
            out.append({**ligne(simulate(tr, mas(force_prior=k), s)),
                        "bras": f"MAS_k{k:g}", "kappa": k, "scen": name, "rep": rep})
    return out


def rep_estimator(rep):
    """End-of-day competence estimates next to the true multipliers."""
    out = []
    for name in ("goma_baseline", HET):
        s = SCENARIOS[name]
        tr = generate_day_trace(s, seed=111_000_000 + rep)
        for e in ("ewma", "corrige"):
            pol = mas(estimateur=e)
            simulate(tr, pol, s)
            for g in pol.guichets:
                for t, m in g.mult_hat.items():
                    true = s.server_skills[g.sid][t] if s.server_skills else 1.0
                    out.append(dict(scen=name, estimator=e, rep=rep, server=g.sid,
                                    task=t, estimate=m, true=true))
    return out


# ---------------------------------------------------------------- reports
def paired(d, a, b, col="ede"):
    x = d[d.bras == a].sort_values("rep")[col].values - d[d.bras == b].sort_values("rep")[col].values
    n, m = len(x), x.mean()
    if n < 2 or np.allclose(x, x[0]):
        return m, m, m, np.nan
    h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h, stats.ttest_1samp(x, 0).pvalue


def show(label, r):
    print(f"  {label:16s} {r[0]:+.4f}  95% CI [{r[1]:+.4f}, {r[2]:+.4f}]  p = {r[3]:.2g}")


def out_main(d):
    print("Table 2: nominal day")
    cols = ["wq_mean", "wq_p90", "sla_urgent", "wq_max", "abandon_rate", "ab_long", "ede", "ede_val"]
    print(d[d.scen == "goma_baseline"].groupby("bras")[cols].mean().loc[list(POLICIES)].round(3).to_string())
    print("\nTable 4: effect of bidding (MAS minus MAO)")
    diff = {}
    for s in FIVE:
        x = d[d.scen == s]
        show(LABEL[s], paired(x, "MAS", "MAO"))
        diff[s] = (x[x.bras == "MAS"].sort_values("rep").ede.values
                   - x[x.bras == "MAO"].sort_values("rep").ede.values)
    i = pd.DataFrame({"rep": range(len(diff[HET])), "ede": diff[HET] - diff["goma_baseline"], "bras": "i"})
    show("interaction", paired(pd.concat([i, i.assign(ede=0.0, bras="0")]), "i", "0"))


def out_ablation(d):
    print("Frozen competence: largest |MAS - MAO| over every day, scenario and shortlist size")
    p = d.pivot_table(index=["scen", "rep"], columns="bras", values="ede")
    print("  ", max((p[c] - p["MAO"]).abs().max() for c in p if "figee" in c))
    print("Learned competence, heterogeneous servers")
    for b in ("MAS complet k=8", "MAS complet k=999"):
        show(b[12:], paired(d[d.scen == HET], b, "MAO"))


def out_dose(d):
    print("Figure 2a: gain against skill dispersion")
    ks = sorted(d.k.unique())
    g = [paired(d[d.k == k], "MAS", "MAO") for k in ks]
    for k, r in zip(ks, g):
        show(f"kappa_d = {k}", r)
    r = stats.pearsonr(ks, [x[0] for x in g])
    print(f"  correlation r = {r[0]:.2f}, p = {r[1]:.2g}")
    one = d[d.k == 1.0]
    print("Figure 2b: abandonment by task type")
    for c in ("credit", "ouverture_compte", "depot", "retrait"):
        show(c, paired(one, "MAS", "MAO", f"ab_{c}"))
    print("Gain by quarter of the day")
    for q in range(1, 5):
        show(f"quarter {q}", paired(one, "MAS", "MAO", f"ede_q{q}"))
    m = one[one.bras == "MAS"]
    for c in ("n_messages", "n_cfp", "n_accept"):
        print(f"  {c} per customer: {(m[c] / m.n_arrivals).mean():.2f}")


def out_size(d):
    print("Gain by number of counters")
    for c in sorted(d.valeur.unique()):
        show(f"{c} counters", paired(d[d.valeur == c], "MAS", "MAO"))


def out_load(d):
    print("Table 3: welfare by arrival intensity")
    print(d.pivot_table(index="bras", columns="f", values="ede").loc[
        ["SJF", "MAS", "MAO", "STATIC", "PR-P", "PR-NP", "FCFS"]].round(3).to_string())
    for f in sorted(d.f.unique()):
        show(f"MAS-MAO at {f}", paired(d[d.f == f], "MAS", "MAO"))


def out_frontier(d):
    print("Frontier figure: sweep of gamma")
    print(d.groupby("gamma")[["wq_mean", "ab_long", "ede"]].mean().round(3).to_string())


def out_aversion(d):
    print("Aversion figure: welfare against inequality aversion (floor 0.01)")
    print(d[d.s_min == .01].pivot_table(index="bras", columns="eps", values="ede").round(3).to_string())
    for e in (1.5, 2.0, 3.0):
        show(f"MAS-SJF eps={e}", paired(d[(d.s_min == .01) & (d.eps == e)], "MAS", "SJF"))


def out_kappa(d):
    print("Gain on heterogeneous servers by prior strength kappa")
    for k in (0, 2, 5, 10, 20):
        show(f"kappa = {k}", paired(d[d.scen == HET], f"MAS_k{k}", "MAO"))


def out_estimator(d):
    print("Table 5: competence estimates against ground truth")
    d = d.assign(err=d.estimate - d.true)
    for (s, e), x in d.groupby(["scen", "estimator"], sort=False):
        print(f"  {LABEL[s]:14s} {e:8s} bias {x.err.mean():+.3f}  "
              f"RMSE {np.sqrt((x.err ** 2).mean()):.3f}  s.d. {x.err.std(ddof=0):.3f}")


# name: (replication, report, archived file)
EXPERIMENTS = {
    "main": (rep_main, out_main, "v3_principal.csv"),
    "ablation": (rep_ablation, out_ablation, "v3_decomposition_corrigee.csv"),
    "dose": (rep_dose, out_dose, "v3_benefices.csv"),
    "size": (rep_size, out_size, "v3_taille.csv"),
    "load": (rep_load, out_load, "v3_charge.csv"),
    "frontier": (rep_frontier, out_frontier, "v3_frontiere.csv"),
    "aversion": (rep_aversion, out_aversion, "v3_aversion.csv"),
    "kappa": (rep_kappa, out_kappa, "kappa/campagne.csv"),
    "estimator": (rep_estimator, out_estimator, None),
}


def compare(d, path):
    """Largest absolute difference with an archived file, on shared columns."""
    a = pd.read_csv(path)
    keys = [c for c in ("bras", "scen", "k", "kappa", "valeur", "f", "gamma", "eps", "s_min", "rep")
            if c in d and c in a]
    a, d = a.copy(), d.copy()
    for t in (a, d):
        for c in keys:
            if t[c].dtype != object:
                t[c] = t[c].astype(float).fillna(-1.0)
    m = d.merge(a, on=keys, suffixes=("", "_arch"))
    num = [c[:-5] for c in m if c.endswith("_arch") and m[c].dtype != object]
    worst = max((m[c] - m[c + "_arch"]).abs().max() for c in num)
    ok = len(m) == len(d) and worst < 1e-9
    print(f"  {'IDENTICAL' if ok else 'DIFFERENT'} to {path}: {len(m)}/{len(d)} rows matched, "
          f"{len(num)} columns, largest difference {worst:.2g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="+", choices=[*EXPERIMENTS, "all"])
    ap.add_argument("--reps", type=int, default=30, help="simulated days (paper: 30)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="parallel processes")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--compare", type=Path, metavar="DIR", help="folder of archived CSV files")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = list(EXPERIMENTS) if "all" in a.experiment else a.experiment
    with ProcessPoolExecutor(a.jobs) as pool:
        for n in names:
            rep, report, archive = EXPERIMENTS[n]
            d = pd.DataFrame([r for rows in pool.map(rep, range(a.reps)) for r in rows])
            d.to_csv(a.out / f"{n}.csv", index=False)
            print(f"\n===== {n}  ({a.out / (n + '.csv')})")
            report(d)
            if a.compare and archive:
                compare(d, a.compare / archive)


if __name__ == "__main__":
    main()
