"""Indicateurs de performance (KPI) d'une journée simulée.

KPI principaux, alignes sur les hypothèses du mémoire (H1 notamment) :

- Wq        : temps d'attente (moyenne, médiane, p90, p95) des clients servis ;
- Gini brut : coefficient de Gini des temps d'attente — mesure d'inéquité
              (0 = attentes parfaitement égales ; H1 visé < 0,28). ATTENTION :
              le Gini brut pénalise AUSSI la priorisation sociale voulue
              (servir un urgent avant un normal accroît la dispersion) ;
- Gini normalisé (équité selon les besoins) : Gini des attentes divisées par
              la cible de la classe (5 min pour urgent ... 30 min pour
              normal). Il mesure l'inéquité RÉSIDUELLE une fois les
              priorités sociales prises en compte : c'est l'indicateur
              d'équité aligne avec la définition du mémoire (les deux
              sont rapportés) ;
- Abandon   : taux d'abandon (clients partis avant d'être servis) ;
- SLA       : % de clients servis dans la cible d'attente de leur classe ;
- Satisfaction : score par client dans [0, 1], décroissant avec l'attente
              relative à la cible de sa classe (0 si abandon), moyenne ;
- rho       : taux d'occupation des guichets pendant les heures d'ouverture ;
- Overtime  : minutes de service après la fermeture pour vider la file.
"""

from __future__ import annotations

import math

import numpy as np

from .entities import WAIT_TARGET_MIN, ClientClass


def gini(values) -> float:
    """Coefficient de Gini (0 = égalité parfaite). Attentes nulles admises."""
    x = np.sort(np.asarray(list(values), dtype=float))
    n = len(x)
    if n == 0:
        return 0.0
    s = x.sum()
    if s <= 0:
        return 0.0
    cum = np.cumsum(x)
    # formule standard : G = (n + 1 - 2 * sum(cum) / s) / n
    return float((n + 1 - 2 * (cum / s).sum()) / n)


def satisfaction(wait: float, cls: ClientClass) -> float:
    """Satisfaction individuelle dans [0, 1] : 1 si servi immédiatement,
    ~0,63 à la cible de classe, -> 0 au-delà (décroissance exponentielle).
    Un client qui abandonne a une satisfaction de 0."""
    target = WAIT_TARGET_MIN[cls]
    return math.exp(-wait / target)


def summarize_run(result) -> dict:
    """Resume une journée simulée en un dictionnaire de KPI scalaires."""
    cfg = result.config
    recs = result.records
    served = [r for r in recs if r.served]
    abandoned = [r for r in recs if r.abandoned]
    waits = np.array([r.waiting_time() for r in served], dtype=float)

    row: dict = {
        "policy": result.policy_name,
        "scenario": cfg.name,
        "n_arrivals": len(recs),
        "n_served": len(served),
        "n_abandoned": len(abandoned),
        "abandon_rate": len(abandoned) / max(len(recs), 1),
        "n_preemptions": sum(r.n_preemptions for r in recs),
        "overtime_min": result.overtime_min,
    }

    if len(waits):
        norm_waits = np.array(
            [r.waiting_time() / WAIT_TARGET_MIN[r.cls] for r in served]
        )
        row.update(
            wq_mean=float(waits.mean()),
            wq_median=float(np.median(waits)),
            wq_p90=float(np.percentile(waits, 90)),
            wq_p95=float(np.percentile(waits, 95)),
            wq_max=float(waits.max()),
            gini_wq=gini(waits),
            gini_wq_norm=gini(norm_waits),
        )
    else:
        row.update(wq_mean=np.nan, wq_median=np.nan, wq_p90=np.nan,
                   wq_p95=np.nan, wq_max=np.nan, gini_wq=np.nan,
                   gini_wq_norm=np.nan)

    # satisfaction moyenne sur TOUS les arrivants (les abandons comptent 0)
    sats = [satisfaction(r.waiting_time(), r.cls) for r in served] + [0.0] * len(abandoned)
    row["satisfaction"] = float(np.mean(sats)) if sats else np.nan

    # SLA global : % de clients servis dans la cible de leur classe
    # Attente excessive : % de clients ayant attendu > 2x leur cible
    # (mesure d'équité opérationnelle : "personne ne doit attendre le
    # double de ce que sa situation justifie")
    if served:
        ok = [r.waiting_time() <= WAIT_TARGET_MIN[r.cls] for r in served]
        row["sla_global"] = float(np.mean(ok))
        excess = [r.waiting_time() > 2.0 * WAIT_TARGET_MIN[r.cls] for r in served]
        row["excess_rate"] = float(np.mean(excess))
    else:
        row["sla_global"] = np.nan
        row["excess_rate"] = np.nan

    # occupation moyenne des guichets pendant les heures d'ouverture
    horizon = cfg.open_minutes
    busy = sum(min(s.busy_time, horizon + result.overtime_min) for s in result.servers)
    row["utilization"] = busy / (cfg.n_servers * (horizon + result.overtime_min)) \
        if horizon > 0 else np.nan

    # KPI par classe (attente moyenne, p90, SLA)
    for cls in ClientClass:
        sub = [r for r in served if r.cls is cls]
        key = cls.value
        if sub:
            w = np.array([r.waiting_time() for r in sub])
            row[f"wq_mean_{key}"] = float(w.mean())
            row[f"wq_p90_{key}"] = float(np.percentile(w, 90))
            row[f"sla_{key}"] = float(np.mean(w <= WAIT_TARGET_MIN[cls]))
            row[f"n_{key}"] = len(sub)
        else:
            row[f"wq_mean_{key}"] = np.nan
            row[f"wq_p90_{key}"] = np.nan
            row[f"sla_{key}"] = np.nan
            row[f"n_{key}"] = 0

    return row


def composite_score(row: dict) -> float:
    """Score multi-objectifs J (plus petit = meilleur) combinant les trois
    axes du mémoire — efficacité, équité (selon les besoins), satisfaction :

        J = 0,4 * (Wq_moyen / 30 min) + 0,3 * (Gini_normalise / 0,42)
          + 0,2 * (taux d'abandon / 10 %) + 0,1 * (1 - satisfaction)

    L'équité entre dans J via le Gini NORMALISÉ par les besoins (attente /
    cible de classe) : c'est l'inéquité résiduelle une fois les priorités
    sociales voulues prises en compte (le Gini brut, rapporte par ailleurs,
    compterait la priorisation elle-meme comme une injustice). Les
    dénominateurs sont les ordres de grandeur du statu quo PAPS décrits
    dans le mémoire (attente ~30-45 min, Gini > 0,42) : J ~ 1 correspond
    donc au système actuel, J < 1 fait mieux."""
    return float(
        0.4 * (row["wq_mean"] / 30.0)
        + 0.3 * (row["gini_wq_norm"] / 0.42)
        + 0.2 * (row["abandon_rate"] / 0.10)
        + 0.1 * (1.0 - row["satisfaction"])
    )
