"""Distributions de probabilité pour les durées de service, la patience et
les arrivées.

Justification (littérature) :

- Durées de service : la référence empirique majeure est Brown, Gans,
  Mandelbaum, Sakov, Shen, Zeltyn & Zhao (2005), "Statistical Analysis of a
  Téléphone Call Center: A Queueing-Science Perspective", JASA 100(469),
  qui montre sur les données d'une banque ("Anonymous Bank", Technion) que
  les durées de service sont très bien décrites par une LOGNORMALE (et non
  par l'exponentielle supposée dans les modèles M/M/c classiques).
  La lognormale est donc la distribution PAR DÉFAUT du simulateur ;
  l'exponentielle (modèle théorique de référence) et la Pareto-Lomax
  (queues lourdes, utile en analyse de sensibilité) sont aussi fournies.

- Arrivées : processus de Poisson non homogène (NHPP) avec profil
  d'intensité horaire — standard pour les guichets et centres d'appels
  (mêmes références), simule par la méthode d'amincissement (thinning,
  Lewis & Shedler 1979).

- Patience (abandon) : lognormale par défaut ; Brown et al. (2005) et
  Mandelbaum & Zeltyn documentent des patiences non exponentielles.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

Sampler = Callable[[np.random.Generator], float]


# --------------------------------------------------------------------------
# Durées (service, patience)
# --------------------------------------------------------------------------

def lognormal_params(mean: float, cv: float) -> tuple[float, float]:
    """Convertit (moyenne, coefficient de variation) -> (mu, sigma) de la
    lognormale. cv = ecart-type / moyenne."""
    sigma2 = math.log(1.0 + cv * cv)
    mu = math.log(mean) - sigma2 / 2.0
    return mu, math.sqrt(sigma2)


def make_duration_sampler(dist: str, mean: float, cv: float) -> Sampler:
    """Cree un échantillonneur de durée positive de moyenne `mean`.

    dist : 'lognormal' (défaut recommande), 'exponential', 'pareto',
           'gamma', 'deterministic'.
    Toutes les distributions sont paramétrées pour avoir la même moyenne,
    ce qui permet une analyse de sensibilité a variabilité comparable.
    """
    if dist == "lognormal":
        mu, sigma = lognormal_params(mean, cv)
        return lambda rng: float(rng.lognormal(mu, sigma))
    if dist == "exponential":
        return lambda rng: float(rng.exponential(mean))
    if dist == "pareto":
        # Pareto de type II (Lomax) de moyenne = scale / (alpha - 1).
        # cv contrôle l'épaisseur de queue via alpha (> 2 pour variance finie).
        alpha = 1.0 + math.sqrt(1.0 + 1.0 / max(cv * cv, 1e-9))
        scale = mean * (alpha - 1.0)
        return lambda rng: float(scale * (rng.pareto(alpha)))
    if dist == "gamma":
        k = 1.0 / (cv * cv)
        theta = mean / k
        return lambda rng: float(rng.gamma(k, theta))
    if dist == "deterministic":
        return lambda rng: mean
    raise ValueError(f"distribution inconnue : {dist}")


def lognormal_cdf(x: float, mean: float, cv: float) -> float:
    """CDF de la lognormale paramétrée par (moyenne, cv). Utilisée par
    l'agent pour estimer le risque d'abandon (hasard conditionnel)."""
    if x <= 0.0:
        return 0.0
    mu, sigma = lognormal_params(mean, cv)
    return 0.5 * (1.0 + math.erf((math.log(x) - mu) / (sigma * math.sqrt(2.0))))


# --------------------------------------------------------------------------
# Arrivées : processus de Poisson non homogène (NHPP)
# --------------------------------------------------------------------------

def nhpp_arrival_times(
    rng: np.random.Generator,
    horizon_min: float,
    rate_fn: Callable[[float], float],
    rate_max: float,
) -> list[float]:
    """Genere les instants d'arrivée d'un NHPP sur [0, horizon_min] par
    amincissement (thinning) : on simule un Poisson homogène d'intensité
    rate_max (clients/min) et on accepte l'instant t avec probabilité
    rate_fn(t) / rate_max."""
    times: list[float] = []
    t = 0.0
    while True:
        t += rng.exponential(1.0 / rate_max)
        if t > horizon_min:
            break
        if rng.random() <= rate_fn(t) / rate_max:
            times.append(t)
    return times


def make_hourly_rate_fn(
    hourly_rates_per_hour: list[float],
) -> tuple[Callable[[float], float], float]:
    """Construit une fonction d'intensité lambda(t) constante par morceaux
    à partir d'une liste de taux horaires (clients/heure), t en minutes.
    Retourne (rate_fn en clients/min, rate_max en clients/min)."""
    rates_per_min = [r / 60.0 for r in hourly_rates_per_hour]

    def rate_fn(t_min: float) -> float:
        idx = min(int(t_min // 60.0), len(rates_per_min) - 1)
        return rates_per_min[idx]

    return rate_fn, max(rates_per_min)
