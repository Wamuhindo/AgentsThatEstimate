"""Politiques de service classiques (les références de comparaison).

Toutes les politiques implémentent la même interface `Policy` : le moteur
leur demande "quel client servir ensuite ?" à chaque libération de
guichet. Aucune politique n'a accès aux durées de service réelles tirées
d'avance — seulement au type d'opération et aux moyennes historiques.

- FCFS (PAPS)   : premier arrive, premier servi — la référence actuelle.
- PRIO-NP       : priorité statique non préemptive — le client de rang le
                  plus prioritaire passe devant, sans interrompre un
                  service en cours (pratique courante "file prioritaire").
- PRIO-P        : priorité statique préemptive — une urgence interrompt le
                  service d'un client non prioritaire (preemption-reprise).
- SJF (SPT)     : plus courte durée espérée d'abord — optimise le temps
                  d'attente moyen mais pénalise les opérations longues.
"""

from __future__ import annotations

from .entities import PRIORITY_RANK, ClientRecord, Server
from .scenarios import ScenarioConfig


class Policy:
    """Interface commune (patron Stratégie). Les hooks sont optionnels."""

    name: str = "base"
    preemptive: bool = False

    def on_day_start(self, config: ScenarioConfig, ctx) -> None: ...
    def on_arrival(self, rec: ClientRecord, now: float, ctx) -> None: ...
    def on_service_start(self, rec: ClientRecord, now: float, ctx) -> None: ...
    def on_service_end(self, rec: ClientRecord, now: float, ctx) -> None: ...
    def on_abandon(self, rec: ClientRecord, now: float, ctx) -> None: ...
    def on_periodic(self, now: float, ctx) -> None: ...

    def select_next(self, queue: list[ClientRecord], now: float, ctx,
                    srv=None) -> ClientRecord | None:
        """Choisit le prochain client. `srv` est le guichet qui se libère
        (ignoré par les politiques classiques ; utilisé par le SMA)."""
        raise NotImplementedError

    def consider_preemption(self, rec: ClientRecord, now: float, ctx) -> Server | None:
        return None


class FCFSPolicy(Policy):
    """PAPS : le système en place à l'Equity BCDC (ordre des tickets)."""

    name = "FCFS"

    def select_next(self, queue, now, ctx, srv=None):
        return min(queue, key=lambda r: r.arrival)


class PriorityNPPolicy(Policy):
    """Priorite statique non préemptive : tri (rang de classe, arrivée)."""

    name = "PRIO-NP"

    def select_next(self, queue, now, ctx, srv=None):
        return min(queue, key=lambda r: (PRIORITY_RANK[r.cls], r.arrival))


class PriorityPPolicy(Policy):
    """Priorite statique préemptive (preemption-reprise).

    A l'arrivée d'un client strictement plus prioritaire que l'un des
    clients en service, celui-ci est interrompu et retourne en file avec
    son travail restant. Règle brutale mais courante dans la littérature :
    elle sert de borne "tout pour les prioritaires".
    """

    name = "PRIO-P"
    preemptive = True

    def select_next(self, queue, now, ctx, srv=None):
        return min(queue, key=lambda r: (PRIORITY_RANK[r.cls], r.arrival))

    def consider_preemption(self, rec, now, ctx):
        my_rank = PRIORITY_RANK[rec.cls]
        # cible : le guichet servant le client du rang le moins prioritaire
        candidates = [
            s for s in ctx.servers
            if s.current is not None and PRIORITY_RANK[s.current.cls] > my_rank
        ]
        if not candidates:
            return None
        # parmi eux, interrompre le service commence le plus récemment
        # (moins de travail perdu / de dérangement)
        return max(candidates, key=lambda s: s.segment_start)


class SJFPolicy(Policy):
    """SPT : sert d'abord l'opération la plus courte en espérance.

    On lui donne la connaissance parfaite des moyennes historiques par type
    d'opération (avantage par rapport à l'agent, qui doit les apprendre) :
    c'est donc une référence forte pour le temps d'attente moyen.
    """

    name = "SJF"

    def select_next(self, queue, now, ctx, srv=None):
        return min(queue, key=lambda r: (r.client.expected_service_min, r.arrival))


class SJFEstimePolicy(Policy):
    """SJF qui doit APPRENDRE les durées moyennes au lieu de les recevoir.

    Même règle que `SJFPolicy`, mais la durée attendue d'un type
    d'opération est estimée en ligne par lissage exponentiel, avec
    exactement l'estimateur du prédicteur du SMA (`AgentPredicteur`) :
    alpha = 0,15, prior global 6,0 min. Ce bras mesure quelle part de
    l'avance de SJF vient de son privilège d'information plutôt que de
    la discipline d'ordonnancement elle-même.
    """

    name = "SJF-EST"

    def __init__(self, alpha: float = 0.15, prior_min: float = 6.0):
        self.alpha = alpha
        self.prior = prior_min

    def on_day_start(self, config, ctx) -> None:
        self.s_hat: dict[str, float] = {}
        self.s_global = self.prior

    @staticmethod
    def _type(rec) -> str:
        t = rec.client.service_type
        return t if isinstance(t, str) else t.name

    def on_service_end(self, rec, now, ctx) -> None:
        duree = (rec.completed_at or now) - (rec.first_start or now)
        st = self._type(rec)
        a = self.alpha
        self.s_hat[st] = (1 - a) * self.s_hat.get(st, duree) + a * duree
        self.s_global = (1 - a) * self.s_global + a * duree

    def _estime(self, rec) -> float:
        return self.s_hat.get(self._type(rec), self.s_global)

    def select_next(self, queue, now, ctx, srv=None):
        return min(queue, key=lambda r: (self._estime(r), r.arrival))


def make_baseline_policies() -> list[Policy]:
    return [FCFSPolicy(), PriorityNPPolicy(), PriorityPPolicy(), SJFPolicy()]
