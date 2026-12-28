"""Scenarios de simulation calibrés sur le contexte de l'Equity BCDC (Goma).

Le scénario de référence `goma_baseline` reproduit une journée de guichet
de 8h00 à 16h00 (480 min) avec :

- un profil d'arrivées non homogène (pointe du matin, creux de midi),
- ~15 % de clients relevant d'une priorité sociale (module 6 du cahier des
  charges : urgence, maladie, femme enceinte, handicap, personne âgée),
- une validation des priorités (module Validateur) : une fraction des
  demandes de priorité est rejetée et traitée comme NORMAL,
- des durées de service LOGNORMALES par type d'opération (cf.
  distributions.py pour la justification bibliographique),
- une patience lognormale (abandon de la file si l'attente la dépasse).

L'intensité est calibrée pour reproduire la congestion décrite dans le
mémoire : attentes moyennes de l'ordre de 30-45 min en PAPS/FCFS avec des
pointes dépassant l'heure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .entities import ClientClass, ServiceType


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    n_servers: int
    open_minutes: float
    # taux d'arrivée par heure d'ouverture (clients/heure), une valeur par heure
    hourly_rates: list[float]
    # répartition des classes de clients (sommant à 1)
    class_mix: dict[ClientClass, float]
    # probabilité qu'une demande de priorité soit validée par le Validateur
    p_priority_validated: float
    # types d'opérations bancaires (leurs probs somment à 1)
    service_types: list[ServiceType]
    # famille de distribution des durées de service
    service_dist: str = "lognormal"
    # patience : moyenne (min) et cv de la lognormale, multiplicateur par classe
    patience_mean_min: float = 90.0
    patience_cv: float = 0.8
    patience_class_mult: dict[ClientClass, float] = field(default_factory=dict)
    # guichetiers hétérogènes (module 2 du cahier des charges) : une liste
    # de dicts {type_operation: multiplicateur_de_duree} — un par guichet.
    # mult < 1 : le guichetier est plus rapide sur ce type d'opération ;
    # mult > 1 : plus lent. None (défaut) = guichets identiques.
    # Le multiplicateur s'applique à la durée réelle au début du service :
    # le MÊME environnement vaut pour toutes les politiques comparées —
    # seules celles qui savent router intelligemment en tirent profit.
    server_skills: list[dict[str, float]] | None = None

    def mean_service_min(self) -> float:
        return sum(st.prob * st.mean_min for st in self.service_types)

    def offered_load_profile(self) -> list[float]:
        """rho(h) = lambda(h) * E[S] / c, par heure d'ouverture."""
        es = self.mean_service_min()
        return [r * es / 60.0 / self.n_servers for r in self.hourly_rates]


# Types d'opérations : moyennes en minutes, cv, et part de la demande.
# Ordres de grandeur guichet (opérations courantes rapides, ouvertures de
# compte et dossiers crédit nettement plus longs, fortement variables).
_GOMA_SERVICES = [
    ServiceType("retrait", mean_min=4.0, cv=0.85, prob=0.33),
    ServiceType("depot", mean_min=3.5, cv=0.80, prob=0.27),
    ServiceType("virement", mean_min=6.0, cv=0.90, prob=0.12),
    ServiceType("change", mean_min=5.0, cv=0.90, prob=0.07),
    ServiceType("information", mean_min=7.0, cv=1.00, prob=0.09),
    ServiceType("ouverture_compte", mean_min=14.0, cv=0.60, prob=0.07),
    ServiceType("credit", mean_min=18.0, cv=0.70, prob=0.05),
]

_GOMA_CLASS_MIX = {
    ClientClass.NORMAL: 0.78,
    ClientClass.AGEE: 0.08,
    ClientClass.ENCEINTE: 0.04,
    ClientClass.HANDICAPE: 0.03,
    ClientClass.MALADE: 0.04,
    ClientClass.URGENT: 0.03,
}

_GOMA_PATIENCE_MULT = {
    ClientClass.URGENT: 0.6,    # les urgences ne peuvent pas attendre
    ClientClass.MALADE: 0.7,
    ClientClass.ENCEINTE: 0.8,
    ClientClass.HANDICAPE: 0.9,
    ClientClass.AGEE: 1.1,
    ClientClass.NORMAL: 1.0,
}

# Profil horaire 8h-16h : forte pointe 9h-12h, creux 13h-14h.
# Capacité théorique ~ 6 guichets / E[S] ~= 5.9 min -> ~61 clients/h :
# la matinée est durablement saturée (rho ~ 1.2-1.4 de 9h à 12h), ce qui
# reproduit les attentes moyennes de 30-45 min (pointes > 1h) documentées
# dans le mémoire pour l'Equity BCDC de Goma.
_GOMA_HOURLY = [62.0, 88.0, 96.0, 90.0, 66.0, 46.0, 60.0, 48.0]

goma_baseline = ScenarioConfig(
    name="goma_baseline",
    n_servers=6,
    open_minutes=480.0,
    hourly_rates=_GOMA_HOURLY,
    class_mix=_GOMA_CLASS_MIX,
    p_priority_validated=0.90,
    service_types=_GOMA_SERVICES,
    service_dist="lognormal",
    patience_mean_min=90.0,
    patience_cv=0.8,
    patience_class_mult=_GOMA_PATIENCE_MULT,
)

# Jour de paie / fin de mois : afflux +25 %.
goma_jour_paie = ScenarioConfig(
    name="goma_jour_paie",
    n_servers=6,
    open_minutes=480.0,
    hourly_rates=[r * 1.25 for r in _GOMA_HOURLY],
    class_mix=_GOMA_CLASS_MIX,
    p_priority_validated=0.90,
    service_types=_GOMA_SERVICES,
    service_dist="lognormal",
    patience_mean_min=90.0,
    patience_cv=0.8,
    patience_class_mult=_GOMA_PATIENCE_MULT,
)

# Journée calme : charge -30 % (vérifie que l'agent ne dégrade rien hors pointe).
goma_calme = ScenarioConfig(
    name="goma_calme",
    n_servers=6,
    open_minutes=480.0,
    hourly_rates=[r * 0.70 for r in _GOMA_HOURLY],
    class_mix=_GOMA_CLASS_MIX,
    p_priority_validated=0.90,
    service_types=_GOMA_SERVICES,
    service_dist="lognormal",
    patience_mean_min=90.0,
    patience_cv=0.8,
    patience_class_mult=_GOMA_PATIENCE_MULT,
)

# Variante exponentielle (modèle M(t)/M/c de référence, analyse de sensibilité).
goma_exponential = ScenarioConfig(
    name="goma_exponential",
    n_servers=6,
    open_minutes=480.0,
    hourly_rates=_GOMA_HOURLY,
    class_mix=_GOMA_CLASS_MIX,
    p_priority_validated=0.90,
    service_types=_GOMA_SERVICES,
    service_dist="exponential",
    patience_mean_min=90.0,
    patience_cv=0.8,
    patience_class_mult=_GOMA_PATIENCE_MULT,
)

# Guichetiers hétérogènes : mêmes taux d'arrivée que la journée type, mais
# les 6 guichetiers ont des affinités différentes (affectation
# guichetier <-> service du module 2). Les multiplicateurs sont calibrés
# pour que la CAPACITÉ MOYENNE reste ~identique au cas homogène (les
# gains d'un côté compensent les pertes de l'autre) : ainsi, toute
# différence de performance vient du ROUTAGE, pas d'une capacité accrue.
#   - guichets 0-1 : "caissiers"    -> rapides sur retrait/dépôt/change,
#                                      lents sur crédit/ouverture ;
#   - guichets 2-3 : "conseillers"  -> l'inverse ;
#   - guichets 4-5 : "polyvalents"  -> neutres.
_CAISSIER = {"retrait": 0.80, "depot": 0.80, "change": 0.85,
             "virement": 0.95, "information": 1.00,
             "ouverture_compte": 1.30, "credit": 1.35}
_CONSEILLER = {"retrait": 1.20, "depot": 1.20, "change": 1.15,
               "virement": 1.05, "information": 0.95,
               "ouverture_compte": 0.75, "credit": 0.70}
_POLYVALENT = {t.name: 1.0 for t in _GOMA_SERVICES}

goma_heterogene = ScenarioConfig(
    name="goma_heterogene",
    n_servers=6,
    open_minutes=480.0,
    hourly_rates=_GOMA_HOURLY,
    class_mix=_GOMA_CLASS_MIX,
    p_priority_validated=0.90,
    service_types=_GOMA_SERVICES,
    service_dist="lognormal",
    patience_mean_min=90.0,
    patience_cv=0.8,
    patience_class_mult=_GOMA_PATIENCE_MULT,
    server_skills=[_CAISSIER, _CAISSIER, _CONSEILLER, _CONSEILLER,
                   _POLYVALENT, _POLYVALENT],
)

SCENARIOS: dict[str, ScenarioConfig] = {
    s.name: s
    for s in [goma_baseline, goma_jour_paie, goma_calme, goma_exponential,
              goma_heterogene]
}
