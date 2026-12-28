"""Generation, sauvegarde, chargement et calibration des traces de clients.

Une *trace* est la liste complète des clients d'une journée : instant
d'arrivée, classe, type d'opération, durée de service réelle, patience.
La même trace est rejouée sous chaque politique (nombres aléatoires
communs), ce qui rend les comparaisons appariées.

Le module accepte aussi des traces externes au format CSV (données réelles
collectees a la banque, ou datasets publics comme le call center
"Anonymous Bank" du Technion), et fournit un outil d'ajustement de
distribution (lognormale / exponentielle / Pareto) pour calibrer le
simulateur sur ces données.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .distributions import (
    make_duration_sampler,
    make_hourly_rate_fn,
    nhpp_arrival_times,
)
from .entities import Client, ClientClass
from .scenarios import ScenarioConfig


def generate_day_trace(config: ScenarioConfig, seed: int) -> list[Client]:
    """Genere la trace d'une journée selon le scénario (une réplication)."""
    rng = np.random.default_rng(seed)

    rate_fn, rate_max = make_hourly_rate_fn(config.hourly_rates)
    arrivals = nhpp_arrival_times(rng, config.open_minutes, rate_fn, rate_max)

    classes = list(config.class_mix.keys())
    class_probs = np.array([config.class_mix[c] for c in classes])
    class_probs = class_probs / class_probs.sum()

    st_list = config.service_types
    st_probs = np.array([st.prob for st in st_list])
    st_probs = st_probs / st_probs.sum()
    samplers = {
        st.name: make_duration_sampler(config.service_dist, st.mean_min, st.cv)
        for st in st_list
    }

    clients: list[Client] = []
    for cid, t in enumerate(arrivals):
        cls = classes[rng.choice(len(classes), p=class_probs)]
        # Module Validateur : une demande de priorité peut être rejetée,
        # le client est alors traite comme NORMAL par les politiques.
        if cls is not ClientClass.NORMAL and rng.random() > config.p_priority_validated:
            effective = ClientClass.NORMAL
        else:
            effective = cls

        st = st_list[rng.choice(len(st_list), p=st_probs)]
        service_time = max(0.25, samplers[st.name](rng))

        pat_mult = config.patience_class_mult.get(cls, 1.0)
        pat_sampler = make_duration_sampler(
            "lognormal", config.patience_mean_min * pat_mult, config.patience_cv
        )
        patience = max(2.0, pat_sampler(rng))

        clients.append(
            Client(
                cid=cid,
                arrival_min=t,
                client_class=cls,
                effective_class=effective,
                service_type=st.name,
                service_time_min=service_time,
                expected_service_min=st.mean_min,
                patience_min=patience,
            )
        )
    return clients


# --------------------------------------------------------------------------
# Import / export CSV (permet d'injecter des traces réelles)
# --------------------------------------------------------------------------

CSV_COLUMNS = [
    "cid", "arrival_min", "client_class", "effective_class",
    "service_type", "service_time_min", "expected_service_min", "patience_min",
]


def save_trace_csv(trace: list[Client], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for c in trace:
            w.writerow([
                c.cid, f"{c.arrival_min:.4f}", c.client_class.value,
                c.effective_class.value, c.service_type,
                f"{c.service_time_min:.4f}", f"{c.expected_service_min:.4f}",
                f"{c.patience_min:.4f}",
            ])


def load_trace_csv(path: str | Path) -> list[Client]:
    """Charge une trace CSV (colonnes de CSV_COLUMNS). Pour des données
    réelles sans patience observée, mettre une valeur élevée (p.ex. 999)."""
    clients: list[Client] = []
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            clients.append(
                Client(
                    cid=int(row["cid"]),
                    arrival_min=float(row["arrival_min"]),
                    client_class=ClientClass(row["client_class"]),
                    effective_class=ClientClass(row["effective_class"]),
                    service_type=row["service_type"],
                    service_time_min=float(row["service_time_min"]),
                    expected_service_min=float(row["expected_service_min"]),
                    patience_min=float(row["patience_min"]),
                )
            )
    clients.sort(key=lambda c: c.arrival_min)
    return clients


# --------------------------------------------------------------------------
# Calibration : ajustement de distributions sur des durées observées
# --------------------------------------------------------------------------

def fit_service_distribution(samples_min: "np.ndarray | list[float]") -> dict:
    """Ajuste lognormale, exponentielle et Pareto (Lomax) sur des durées de
    service observées et compare par AIC et test de Kolmogorov-Smirnov.

    Retourne un dict {famille: {params, aic, ks_pvalue}} trié par AIC
    croissant : la première famille est la mieux ajustée. Sur des données
    de guichet/centre d'appels bancaires, la lognormale est attendue en
    tête (Brown et al., 2005, JASA).
    """
    from scipy import stats

    x = np.asarray(samples_min, dtype=float)
    x = x[x > 0]
    n = len(x)
    results: dict[str, dict] = {}

    fits = {
        "lognormal": (stats.lognorm, dict(floc=0)),
        "exponential": (stats.expon, dict(floc=0)),
        "pareto_lomax": (stats.lomax, dict(floc=0)),
    }
    for name, (dist, kw) in fits.items():
        params = dist.fit(x, **kw)
        ll = float(np.sum(dist.logpdf(x, *params)))
        k = len(params) - 1  # loc est fixe a 0
        aic = 2 * k - 2 * ll
        ks = stats.kstest(x, dist.cdf, args=params)
        results[name] = {
            "params": params,
            "aic": aic,
            "ks_stat": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "n": n,
        }
    return dict(sorted(results.items(), key=lambda kv: kv[1]["aic"]))
