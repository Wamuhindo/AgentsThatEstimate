"""Harnais de mesure v2 : bien-être EDE d'Atkinson et abandons par type.

Ce module fige la METRIQUE utilisée par l'article ICAART v2, afin que
toute campagne ultérieure (y compris la campagne LLM) soit mesurée
exactement comme les résultats déjà publiés dans le tableau 1.

Rappel de la définition (section « Need-Normalized EDE Welfare ») :

    s_i = exp(-W_{q,i} / T_{k(i)})        satisfaction normalisée au besoin
    s_i = s_min                           si le client a abandonné
    EDE_1 = exp( E[log s] )               équivalent également distribué

Le plancher `s_min` évite qu'un seul abandon (satisfaction nulle) annule
la moyenne géométrique ; c'est une limite assumée, discutée dans
l'article.
"""

from __future__ import annotations

import numpy as np

from sgfab_sim.entities import WAIT_TARGET_MIN
from sgfab_sim.metrics import summarize_run

# Plancher de satisfaction attribué à un abandon.
S_MIN = 0.01

# Poids de valeur métier déclarés AVANT la mesure (économie de la banque
# de détail : le crédit et l'acquisition de compte portent la rentabilité,
# les opérations transactionnelles sont des centres de coût).
VALEUR_METIER: dict[str, float] = {
    "credit": 20.0,
    "ouverture_compte": 10.0,
    "virement": 2.0,
    "change": 2.0,
    "retrait": 1.0,
    "depot": 1.0,
    "information": 1.0,
}

# Les tâches « longues » et conséquentes : celles dont l'abandon coûte le
# plus cher au client comme à la banque.
TYPES_LONGS = ("ouverture_compte", "credit")


def _nom_type(rec) -> str:
    """Nom du type d'opération, que la trace stocke l'objet ou son nom."""
    t = rec.client.service_type
    return t if isinstance(t, str) else t.name


def _satisfactions(records) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (satisfactions, poids de valeur métier) par client."""
    s, v = [], []
    for r in records:
        if r.abandoned:
            s.append(S_MIN)
        elif r.served:
            attente = (r.first_start or 0.0) - r.arrival
            s.append(float(np.exp(-max(attente, 0.0) / WAIT_TARGET_MIN[r.cls])))
        else:
            continue    # encore en service à la fermeture : non compté
        v.append(VALEUR_METIER.get(_nom_type(r), 1.0))
    return np.asarray(s, dtype=float), np.asarray(v, dtype=float)


def ede(records, epsilon: float = 1.0, ponderer_valeur: bool = False) -> float:
    """Equivalent également distribué d'Atkinson (1970) des satisfactions.

    epsilon = 0 : utilitariste (moyenne) ; epsilon = 1 : moyenne
    géométrique ; epsilon grand : tend vers le critère rawlsien.
    """
    s, v = _satisfactions(records)
    if s.size == 0:
        return 0.0
    w = v / v.sum() if ponderer_valeur else np.full(s.size, 1.0 / s.size)
    if abs(epsilon - 1.0) < 1e-9:
        return float(np.exp(np.sum(w * np.log(s))))
    return float(np.sum(w * s ** (1.0 - epsilon)) ** (1.0 / (1.0 - epsilon)))


def abandons_par_type(records) -> dict[str, float]:
    """Taux d'abandon par type d'opération, plus l'agrégat des tâches longues."""
    arr: dict[str, int] = {}
    ab: dict[str, int] = {}
    for r in records:
        t = _nom_type(r)
        arr[t] = arr.get(t, 0) + 1
        if r.abandoned:
            ab[t] = ab.get(t, 0) + 1
    out = {f"ab_{t}": ab.get(t, 0) / n for t, n in arr.items()}
    n_long = sum(arr.get(t, 0) for t in TYPES_LONGS)
    out["ab_long"] = (sum(ab.get(t, 0) for t in TYPES_LONGS) / n_long
                      if n_long else 0.0)
    return out


def ligne(result) -> dict:
    """Une ligne de résultat complète : KPI classiques + mesures v2."""
    row = summarize_run(result)
    row["ede"] = ede(result.records, 1.0, False)
    row["ede_val"] = ede(result.records, 1.0, True)
    row.update(abandons_par_type(result.records))
    row["n_preempt"] = sum(r.n_preemptions for r in result.records)
    return row
