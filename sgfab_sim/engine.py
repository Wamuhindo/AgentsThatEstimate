"""Moteur de simulation à événements discrets (DES).

File d'attente virtuelle unique + c guichets identiques (organisation par
ticket électronique, comme dans les banques de Goma). Événements :

- ARRIVÉE      : un client rejoint la file (et un abandon est programme) ;
- FIN_SERVICE  : un guichet se libère, la politique choisit le suivant ;
- ABANDON      : le client quitte la file si sa patience est épuisée avant
                 son premier passage au guichet ;
- CONTRÔLE     : tic périodique (défaut 10 min) permettant aux politiques
                 adaptatives (agent) d'observer et de se réajuster.

La politique de service est injectée (patron Stratégie) : le moteur est
strictement identique pour toutes les politiques comparées, seule la
décision "quel client servir ensuite ?" (et l'éventuelle préemption)
change. Les politiques n'ont jamais accès aux durées réelles tirées
d'avance (information cachée), seulement aux types de service et à leurs
propres estimations.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from .entities import Client, ClientRecord, Server
from .scenarios import ScenarioConfig

ARRIVAL, DEPARTURE, ABANDON, CONTROL = 0, 1, 2, 3


@dataclass
class SimulationResult:
    policy_name: str
    config: ScenarioConfig
    records: list[ClientRecord]
    servers: list[Server]
    # série temporelle (t, longueur de file, guichets occupés)
    timeseries: list[tuple[float, int, int]] = field(default_factory=list)

    @property
    def overtime_min(self) -> float:
        """Minutes de service au-delà de l'heure de fermeture."""
        ends = [r.completed_at for r in self.records if r.completed_at is not None]
        if not ends:
            return 0.0
        return max(0.0, max(ends) - self.config.open_minutes)


class Engine:
    """Contexte d'exécution exposé aux politiques (lecture seule attendue)."""

    def __init__(self, trace: list[Client], policy, config: ScenarioConfig,
                 control_dt: float = 10.0):
        self.config = config
        self.policy = policy
        self.control_dt = control_dt
        self.records = [ClientRecord(c) for c in sorted(trace, key=lambda c: c.arrival_min)]
        self.servers = [Server(i) for i in range(config.n_servers)]
        self.queue: list[ClientRecord] = []
        self.now = 0.0
        self._heap: list[tuple[float, int, int, object]] = []
        self._seq = 0
        self.timeseries: list[tuple[float, int, int]] = []

    # ------------------------------------------------------------------
    def _push(self, t: float, kind: int, payload: object) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, kind, payload))

    def n_busy(self) -> int:
        return sum(0 if s.idle else 1 for s in self.servers)

    def idle_servers(self) -> list[Server]:
        return [s for s in self.servers if s.idle]

    # ------------------------------------------------------------------
    def run(self) -> SimulationResult:
        for rec in self.records:
            self._push(rec.arrival, ARRIVAL, rec)
        t = self.control_dt
        while t <= self.config.open_minutes:
            self._push(t, CONTROL, None)
            t += self.control_dt

        self.policy.on_day_start(self.config, self)

        while self._heap:
            t, _, kind, payload = heapq.heappop(self._heap)
            self.now = t

            if kind == ARRIVAL:
                rec = payload
                self.queue.append(rec)
                self._push(t + rec.client.patience_min, ABANDON, rec)
                self.policy.on_arrival(rec, t, self)
                self._dispatch(t)
                if rec in self.queue and getattr(self.policy, "preemptive", False):
                    srv = self.policy.consider_preemption(rec, t, self)
                    if srv is not None:
                        self._preempt(srv, rec, t)

            elif kind == DEPARTURE:
                srv, token = payload
                if srv.token != token:      # événement périmé (préemption)
                    continue
                rec = srv.current
                srv.busy_time += t - srv.segment_start
                srv.served_count += 1
                rec.completed_at = t
                srv.current = None
                self.policy.on_service_end(rec, t, self)
                self._dispatch(t)

            elif kind == ABANDON:
                rec = payload
                # abandon seulement si le client attend toujours son premier
                # passage au guichet (un client déjà appelé ne repart pas)
                if rec.first_start is None and rec in self.queue:
                    self.queue.remove(rec)
                    rec.abandoned_at = t
                    self.policy.on_abandon(rec, t, self)

            elif kind == CONTROL:
                self.policy.on_periodic(t, self)

            self.timeseries.append((t, len(self.queue), self.n_busy()))

        return SimulationResult(
            policy_name=self.policy.name,
            config=self.config,
            records=self.records,
            servers=self.servers,
            timeseries=self.timeseries,
        )

    # ------------------------------------------------------------------
    def _dispatch(self, t: float) -> None:
        idle = self.idle_servers()
        while idle and self.queue:
            srv = idle.pop()
            # le guichet concerne est transmis à la politique : les
            # politiques classiques l'ignorent, le SMA s'en sert pour
            # l'appel d'offres (le choix peut dépendre du guichetier)
            rec = self.policy.select_next(self.queue, t, self, srv)
            if rec is None:
                break
            self.queue.remove(rec)
            self._start_service(srv, rec, t)

    def _start_service(self, srv: Server, rec: ClientRecord, t: float) -> None:
        srv.current = rec
        srv.token += 1
        srv.segment_start = t
        if rec.first_start is None:
            rec.first_start = t
            # guichetiers hétérogènes (option server_skills du scénario) :
            # la durée réelle dépend de l'affinité du guichetier avec le
            # type d'opération (multiplicateur applique au PREMIER début
            # de service ; approximation documentée en cas de reprise sur
            # un autre guichet après préemption). Le même environnement
            # s'applique à TOUTES les politiques — seules les politiques
            # qui savent exploiter cette structure en tirent avantage.
            skills = getattr(self.config, "server_skills", None)
            if skills:
                mult = skills[srv.sid].get(rec.client.service_type, 1.0)
                rec.remaining_min = rec.client.service_time_min * mult
        rec.server_id = srv.sid
        self._push(t + rec.remaining_min, DEPARTURE, (srv, srv.token))
        self.policy.on_service_start(rec, t, self)

    def _preempt(self, srv: Server, new_rec: ClientRecord, t: float) -> None:
        """Preemption-reprise : le client interrompu garde son travail
        restant et retourne dans la file (il sera rappelé plus tard)."""
        cur = srv.current
        cur.remaining_min -= (t - srv.segment_start)
        cur.remaining_min = max(cur.remaining_min, 0.05)
        cur.n_preemptions += 1
        srv.busy_time += t - srv.segment_start
        srv.token += 1                       # invalide la FIN_SERVICE en cours
        srv.current = None
        self.queue.append(cur)
        self.queue.remove(new_rec)
        self._start_service(srv, new_rec, t)


def simulate(trace: list[Client], policy, config: ScenarioConfig,
             control_dt: float = 10.0) -> SimulationResult:
    """Rejoue la trace sous la politique donnée et retourne le résultat."""
    return Engine(trace, policy, config, control_dt).run()
