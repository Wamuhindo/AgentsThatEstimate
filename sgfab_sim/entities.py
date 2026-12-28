"""Entites du système : classes de clients, types de service, client, trace.

Les classes de clients reprennent les types de priorité du cahier des charges
SIGFAB (module 6) : personne âgée/senior, femme enceinte, handicap, maladie,
urgence — plus la classe NORMAL (aucune priorité).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ClientClass(str, Enum):
    """Classe (priorité sociale) d'un client."""

    URGENT = "urgent"
    MALADE = "malade"
    ENCEINTE = "enceinte"
    HANDICAPE = "handicape"
    AGEE = "agee"          # personne âgée / senior
    NORMAL = "normal"


# Rang de priorité statique (0 = le plus prioritaire) utilisé par les
# politiques PRIO-NP et PRIO-P. Reflètent l'ordre social retenu dans le
# mémoire : urgences d'abord, puis malades / femmes enceintes / handicapés,
# puis personnes âgées, puis clients ordinaires.
PRIORITY_RANK: dict[ClientClass, int] = {
    ClientClass.URGENT: 0,
    ClientClass.MALADE: 1,
    ClientClass.ENCEINTE: 1,
    ClientClass.HANDICAPE: 1,
    ClientClass.AGEE: 2,
    ClientClass.NORMAL: 3,
}

# Cible d'attente (minutes) par classe : sert au SLA et à la fonction de
# satisfaction. Une attente <= cible est considérée comme un bon service.
WAIT_TARGET_MIN: dict[ClientClass, float] = {
    ClientClass.URGENT: 5.0,
    ClientClass.MALADE: 10.0,
    ClientClass.ENCEINTE: 10.0,
    ClientClass.HANDICAPE: 10.0,
    ClientClass.AGEE: 15.0,
    ClientClass.NORMAL: 30.0,
}


@dataclass(frozen=True)
class ServiceType:
    """Type d'opération bancaire au guichet.

    mean_min / cv : paramètres de la durée de service (moyenne en minutes et
    coefficient de variation) pour la distribution choisie dans le scénario.
    """

    name: str
    mean_min: float
    cv: float
    prob: float  # probabilité qu'un client demande ce service


@dataclass(frozen=True)
class Client:
    """Un client de la trace (immuable : la même trace est rejouée par
    chaque politique — technique des nombres aléatoires communs).

    service_time_min est la durée *réelle* (tirée à l'avance) : elle n'est
    connue du simulateur qu'a la fin du service ; les politiques n'y ont pas
    accès (elles ne voient que le type de service et des estimations).
    """

    cid: int
    arrival_min: float            # minute d'arrivée depuis l'ouverture
    client_class: ClientClass     # classe réelle (déclarée et justifiee)
    effective_class: ClientClass  # classe après validation (module Validateur)
    service_type: str
    service_time_min: float       # durée de service réelle (cachée aux politiques)
    expected_service_min: float   # E[S | type] historique (connu du guichet)
    patience_min: float           # temps au bout duquel le client abandonne


@dataclass
class ClientRecord:
    """Etat mutable d'un client pendant une simulation (un par politique)."""

    client: Client
    first_start: float | None = None     # premier passage au guichet
    completed_at: float | None = None
    abandoned_at: float | None = None
    remaining_min: float = 0.0           # travail restant (preemption-resume)
    n_preemptions: int = 0
    server_id: int | None = None

    def __post_init__(self) -> None:
        self.remaining_min = self.client.service_time_min

    # ---- proprietes de lecture utilisées par les politiques et les KPI ----
    @property
    def arrival(self) -> float:
        return self.client.arrival_min

    @property
    def cls(self) -> ClientClass:
        return self.client.effective_class

    @property
    def served(self) -> bool:
        return self.completed_at is not None

    @property
    def abandoned(self) -> bool:
        return self.abandoned_at is not None

    def waiting_time(self) -> float | None:
        """Temps total passe a attendre (hors service), y compris les
        interruptions dues aux préemptions. None si le client a abandonné."""
        if self.completed_at is None:
            return None
        return (self.completed_at - self.client.arrival_min) - self.client.service_time_min

    def wait_before_first_service(self) -> float | None:
        if self.first_start is None:
            return None
        return self.first_start - self.client.arrival_min


@dataclass
class Server:
    """Un guichet."""

    sid: int
    current: ClientRecord | None = None
    segment_start: float = 0.0   # début du segment de service en cours
    busy_time: float = 0.0       # temps cumule d'occupation
    token: int = 0               # invalide les événements FIN_SERVICE périmés
    served_count: int = 0

    @property
    def idle(self) -> bool:
        return self.current is None
