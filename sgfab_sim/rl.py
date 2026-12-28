"""Baseline par apprentissage par renforcement (Q-learning tabulaire).

POURQUOI CETTE BASELINE
-----------------------
L'article reconnaît qu'il se compare à des disciplines classiques et non
à un ordonnanceur appris, alors que la littérature récente applique le
RL au contrôle de réseaux de files d'attente. Cette classe comble ce
manque : c'est un ordonnanceur qui APPREND sa règle de répartition, sans
recevoir notre règle c-mu ni notre garde anti-famine.

LA RÉCOMPENSE EST CONSTRUITE POUR OPTIMISER EXACTEMENT L'EDE
------------------------------------------------------------
C'est le point méthodologique important. Le bien-être mesuré dans
l'article est

    EDE_1 = exp( (1/N) * somme_i log s_i ),   s_i = exp(-W_i / T_k(i))

donc log(EDE_1) = (1/N) * somme_i log s_i, avec log s_i = -W_i / T_k(i)
pour un client servi, et log(0,01) pour un client qui abandonne. Comme N
(le nombre d'arrivées) est fixé par la trace, MAXIMISER LE RETOUR NON
ESCOMPTÉ de l'épisode revient exactement à maximiser l'EDE. L'agent RL
optimise donc le critère sur lequel il sera jugé : s'il perd, ce n'est
pas parce qu'on lui a donné le mauvais objectif.

    r_t = -W_i / T_k(i)                    (le client i qu'on vient de servir)
          + 4,605 * (-1) par abandon       survenu depuis la décision
                                            précédente (log 0,01)

ESPACE D'ACTION
---------------
La file a une taille variable : on ne peut pas indexer les clients
directement. On suit donc l'usage de la littérature RL sur files
multiclasses — l'action désigne un SEGMENT de file, et le client le plus
ancien de ce segment est servi. Les sept segments couvrent les grandes
familles de décisions possibles (ancienneté, besoin, durée, type de
tâche), sans jamais exposer notre index.

CE QUE L'AGENT NE REÇOIT PAS
----------------------------
Ni la règle c-mu, ni la garde anti-famine, ni les durées réelles. S'il
affame des clients, cela se verra dans les résultats : c'est une
information, pas un défaut de l'expérience.
"""

from __future__ import annotations

import numpy as np

from .entities import ClientClass, WAIT_TARGET_MIN
from .policies import Policy

# Plancher de satisfaction d'un abandon (cohérent avec v2_harness.S_MIN).
LOG_S_MIN = float(np.log(0.01))

TYPES_COURTS = ("retrait", "depot", "information")
TYPES_LONGS = ("ouverture_compte", "credit")

# --- les sept segments de file que l'action peut désigner --------------
NOMS_ACTIONS = (
    "le plus ancien",                 # 0 — repli PAPS
    "classe prioritaire, plus ancien",# 1 — besoin social
    "classe normale, plus ancien",    # 2 — la majorité ordinaire
    "tache courte, plus ancien",      # 3 — écoulement
    "tache longue, plus ancien",      # 4 — protection du travail conséquent
    "duree estimee la plus courte",   # 5 — efficacité pure
    "attente/cible la plus forte",    # 6 — urgence relative au besoin
)
N_ACTIONS = len(NOMS_ACTIONS)

# --- discrétisation de l'état (tabulaire : il doit rester petit) -------
SEUILS_FILE = (5, 15, 30)            # -> 4 niveaux
SEUILS_PART_PRIO = (0.10, 0.30)      # -> 3 niveaux
SEUILS_PART_LONG = (0.15, 0.35)      # -> 3 niveaux
SEUILS_RETARD = (1.0, 3.0, 6.0)      # max(attente/cible) -> 4 niveaux
N_PHASES = 4                         # quart de journée
N_ETATS = 4 * 3 * 3 * 4 * N_PHASES   # 576


def _niveau(valeur: float, seuils) -> int:
    n = 0
    for s in seuils:
        if valeur > s:
            n += 1
    return n


def _nom_type(rec) -> str:
    t = rec.client.service_type
    return t if isinstance(t, str) else t.name


class RLPolicy(Policy):
    """Ordonnanceur appris par Q-learning tabulaire.

    `entrainer=True` : exploration epsilon-greedy et mise à jour de Q.
    `entrainer=False` : politique gloutonne figée (mode évaluation).
    """

    name = "RL"
    preemptive = False

    def __init__(self, Q: np.ndarray | None = None, entrainer: bool = False,
                 epsilon: float = 0.10, alpha: float = 0.10,
                 escompte: float = 0.99, rng: np.random.Generator | None = None):
        self.Q = np.zeros((N_ETATS, N_ACTIONS)) if Q is None else Q
        self.entrainer = entrainer
        self.epsilon = epsilon
        self.alpha = alpha
        self.escompte = escompte
        self.rng = rng or np.random.default_rng(0)
        self.journal_actions = np.zeros(N_ACTIONS, dtype=int)

    # ---- cycle de vie -------------------------------------------------
    def on_day_start(self, config, ctx) -> None:
        self.open_minutes = config.open_minutes
        # estimations de durée apprises en cours de journée, comme les
        # autres politiques : aucune ne connaît les durées réelles.
        self.s_hat: dict[str, float] = {}
        self.s_global = 6.0
        self._precedent: tuple[int, int, float] | None = None  # (etat, action, r)
        self._penalite_en_attente = 0.0                  # abandons depuis

    def on_service_end(self, rec, now, ctx) -> None:
        t = _nom_type(rec)
        duree = (rec.completed_at or now) - (rec.first_start or now)
        anc = self.s_hat.get(t, self.s_global)
        self.s_hat[t] = 0.8 * anc + 0.2 * max(duree, 0.1)

    def on_abandon(self, rec, now, ctx) -> None:
        # l'abandon est la conséquence différée de décisions passées :
        # il est porté au débit de la prochaine mise à jour.
        self._penalite_en_attente += LOG_S_MIN

    def _s_estime(self, rec) -> float:
        return max(self.s_hat.get(_nom_type(rec), self.s_global), 0.25)

    # ---- état ---------------------------------------------------------
    def _etat(self, queue, now) -> int:
        n = len(queue)
        prio = sum(1 for r in queue if r.cls is not ClientClass.NORMAL)
        longs = sum(1 for r in queue if _nom_type(r) in TYPES_LONGS)
        retard = max(((now - r.arrival) / WAIT_TARGET_MIN[r.cls] for r in queue),
                     default=0.0)
        phase = min(int(now / max(self.open_minutes, 1.0) * N_PHASES), N_PHASES - 1)
        i = _niveau(n, SEUILS_FILE)
        j = _niveau(prio / n if n else 0.0, SEUILS_PART_PRIO)
        k = _niveau(longs / n if n else 0.0, SEUILS_PART_LONG)
        l = _niveau(retard, SEUILS_RETARD)
        return ((((i * 3 + j) * 3 + k) * 4 + l) * N_PHASES) + phase

    # ---- segments de file ---------------------------------------------
    def _candidat(self, action: int, queue, now):
        plus_ancien = lambda sel: min(sel, key=lambda r: r.arrival) if sel else None
        if action == 0:
            return plus_ancien(queue)
        if action == 1:
            return plus_ancien([r for r in queue if r.cls is not ClientClass.NORMAL])
        if action == 2:
            return plus_ancien([r for r in queue if r.cls is ClientClass.NORMAL])
        if action == 3:
            return plus_ancien([r for r in queue if _nom_type(r) in TYPES_COURTS])
        if action == 4:
            return plus_ancien([r for r in queue if _nom_type(r) in TYPES_LONGS])
        if action == 5:
            return min(queue, key=self._s_estime)
        return max(queue, key=lambda r: (now - r.arrival) / WAIT_TARGET_MIN[r.cls])

    # ---- décision + apprentissage --------------------------------------
    def select_next(self, queue, now, ctx, srv=None):
        etat = self._etat(queue, now)

        # mise à jour différée de la décision précédente : on dispose
        # maintenant de l'état suivant, donc du max_a Q(s', a).
        if self.entrainer and self._precedent is not None:
            s0, a0, r0 = self._precedent
            r = r0 + self._penalite_en_attente
            cible = r + self.escompte * float(self.Q[etat].max())
            self.Q[s0, a0] += self.alpha * (cible - self.Q[s0, a0])
        self._penalite_en_attente = 0.0

        if self.entrainer and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(N_ACTIONS))
        else:
            action = int(np.argmax(self.Q[etat]))

        rec = self._candidat(action, queue, now)
        if rec is None:      # segment vide : repli sur le plus ancien
            action, rec = 0, min(queue, key=lambda r: r.arrival)
        self.journal_actions[action] += 1

        # récompense immédiate = log de la satisfaction du client servi
        attente = max(now - rec.arrival, 0.0)
        recompense = -attente / WAIT_TARGET_MIN[rec.cls]
        self._precedent = (etat, action, recompense)
        return rec

    def terminer_episode(self) -> None:
        """Dernière transition de l'épisode : pas d'état suivant.

        Le moteur n'expose pas de hook de fin de journée ; la boucle
        d'entraînement appelle donc cette méthode après chaque
        simulation, pour ne pas perdre la dernière récompense ni les
        abandons survenus après l'ultime décision.
        """
        if self.entrainer and self._precedent is not None:
            s0, a0, r0 = self._precedent
            r = r0 + self._penalite_en_attente
            self.Q[s0, a0] += self.alpha * (r - self.Q[s0, a0])
            self._precedent = None
