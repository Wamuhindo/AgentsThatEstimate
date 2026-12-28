"""Entraînement de la baseline RL, puis évaluation sur les traces de test.

SÉPARATION APPRENTISSAGE / TEST
-------------------------------
Les journées d'entraînement utilisent des graines DISJOINTES de celles de
l'évaluation. L'évaluation reprend exactement les graines des autres
campagnes (20260923 + rep), pour que les tests appariés restent licites.

    entraînement : graines 900000 .. 900000 + n_jours
    évaluation   : graines 20260923 .. 20260923 + 29

    python3 train_rl.py --jours 20000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sgfab_sim.engine import simulate
from sgfab_sim.rl import N_ACTIONS, NOMS_ACTIONS, RLPolicy
from sgfab_sim.scenarios import SCENARIOS
from sgfab_sim.traces import generate_day_trace
from v2_harness import ede, ligne

GRAINE_TRAIN = 900_000
GRAINE_TEST = 20260923


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jours", type=int, default=20000)
    ap.add_argument("--scenario", default="goma_baseline")
    ap.add_argument("--eps-debut", type=float, default=0.30)
    ap.add_argument("--eps-fin", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--out", default="results/rl")
    args = ap.parse_args()

    scn = SCENARIOS[args.scenario]
    dossier = Path(args.out); dossier.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)
    pol = RLPolicy(entrainer=True, alpha=args.alpha, rng=rng)

    courbe, t0 = [], time.time()
    for j in range(args.jours):
        # décroissance linéaire de l'exploration
        pol.epsilon = args.eps_debut + (args.eps_fin - args.eps_debut) * j / max(args.jours - 1, 1)
        trace = generate_day_trace(scn, seed=GRAINE_TRAIN + j)
        res = simulate(trace, pol, scn)
        pol.terminer_episode()
        if j % 25 == 0 or j == args.jours - 1:
            e = ede(res.records)
            courbe.append({"jour": j, "epsilon": pol.epsilon, "ede": e})
            print(f"jour {j:4d}  eps={pol.epsilon:.3f}  ede={e:.4f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)

    np.save(dossier / "q_table.npy", pol.Q)
    pd.DataFrame(courbe).to_csv(dossier / "courbe_apprentissage.csv", index=False)
    visites = (pol.Q != 0).any(axis=1).sum()
    print(f"\nentraînement terminé : {visites}/{pol.Q.shape[0]} états visités")

    # ---- évaluation, politique gloutonne figée ------------------------
    print("\n=== évaluation sur les 30 traces de test ===")
    lignes = []
    for rep in range(30):
        trace = generate_day_trace(scn, seed=GRAINE_TEST + rep)
        ev = RLPolicy(Q=pol.Q, entrainer=False)
        r = ligne(simulate(trace, ev, scn))
        r.update(bras="RL", rep=rep, scen=args.scenario)
        lignes.append(r)
        if rep == 0:
            tot = ev.journal_actions.sum()
            print("  répartition des actions choisies (journée 0) :")
            for i in range(N_ACTIONS):
                print(f"    {NOMS_ACTIONS[i]:32s} {ev.journal_actions[i]:5d} "
                      f"({100 * ev.journal_actions[i] / max(tot, 1):5.1f} %)")
    d = pd.DataFrame(lignes)
    d.to_csv(dossier / "rl_evaluation.csv", index=False)
    print(f"\n  RL : ede={d.ede.mean():.4f}  ede_val={d.ede_val.mean():.4f}  "
          f"wq={d.wq_mean.mean():.2f}  ab_long={d.ab_long.mean():.4f}  "
          f"wq_max={d.wq_max.mean():.1f}")


if __name__ == "__main__":
    main()
