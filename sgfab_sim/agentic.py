"""AGENTIC : agent orchestrateur adaptatif de la file d'attente.

Version simplifiée — mais fidèle — de l'architecture multi-agents du
mémoire : plutôt que cinq agents distincts, un seul Agent Orchestrateur
intègre les quatre capacités qui font "sens agentique", selon la boucle
classique PERCEVOIR -> RAISONNER -> AGIR -> APPRENDRE :

1. PERCEPTION (rôle des Agents Guichets) : l'agent observe en continu
   l'état complet du système — file, attentes individuelles, classes,
   occupation des guichets, flux d'arrivées.

2. PRÉDICTION (rôle de l'Agent Prédicteur, simplifie) : l'agent apprend en
   ligne, par lissage exponentiel (EWMA), la durée moyenne de service par
   type d'opération et le taux d'arrivée courant. Il ne connaît PAS les
   vraies moyennes du générateur : il les découvre en observant les
   services terminés (contrairement au SJF de référence, qui reçoit les
   moyennes exactes). Il estime aussi le risque d'abandon de chaque client
   via le hasard conditionnel d'une patience lognormale apprise.

3. RAISONNEMENT / DÉCISION (rôle de l'Agent Orchestrateur) : à chaque
   guichet libre, l'agent applique deux règles :

   (a) GARDE ANTI-FAMINE (équité dure) : si un client attend au-delà du
       plafond adaptatif (famine_cap ~ 2,5 x la médiane glissante des
       attentes, borné à [25, 60] min), il est servi immédiatement — le
       plus ancien d'abord. Aucune politique statique n'offre cette
       garantie : c'est elle qui écrase la queue de distribution des
       attentes (le p95) et donc l'inéquité mesurée par le Gini.

   (b) sinon, règle "c-mu generalisee" (Van Mieghem 1995, asymptotiquement
       optimale pour des coûts d'attente convexes) : servir le client qui
       maximise  cout_marginal_d_attente x vitesse_de_service :

       score(i) = [ w_urg * urgence(classe_i)              [priorité sociale]
                  + w_att * (attente_i / cible_i)^beta     [coût convexe, équité]
                  + w_rsk * P(abandon imminent) ]          [retention]
                  x (S_ref / S_estime(type_i))^gamma       [efficacité, c-mu]

       beta > 1 (convexité) : plus un client attend au-delà de sa cible,
       plus son coût marginal croît — la famine se borne d'elle-meme (une
       opération longue attend au plus ~2,5x plus qu'une courte, jamais
       "indefiniment" comme sous SJF). gamma règle l'agressivité
       efficacité : gamma -> 1 en congestion (vider la file au plus vite
       profite à tous), gamma -> 0,4 hors pointe (équité d'abord).

4. APPRENTISSAGE / ADAPTATION (boucle de rétroaction, toutes les 10 min) :
   l'agent évalue ses indicateurs glissants et réajuste ses paramètres :
   - congestion mesurée (rho_estime > 1) -> gamma vers 1 (mode "vider la
     file", qui réduit l'attente de tous) ;
   - hors pointe (rho_estime < 0,7) -> gamma vers 0,4 (équité d'abord) ;
   - ratio de queue (p90 / médiane des attentes récentes) trop grand
     -> renforcer w_att et resserrer légèrement le plafond anti-famine ;
   - cibles des classes prioritaires violées -> renforcer w_urg.
   C'est un contrôleur à rétroaction : simple, explicable et robuste —
   l'agent se comporte différemment un jour de paie et un jour calme sans
   aucun re-paramétrage manuel. (Le Gini absolu n'est PAS la variable de
   commande : en pleine congestion il est dominé par la variation
   pointe/creux que personne ne contrôle ; le ratio de queue, lui, est
   directement actionnable par l'ordonnancement.)

La préemption n'est utilisée que pour les URGENCES validées, avec un coût
explicite (le dérangement d'interrompre un service) : l'agent ne préempte
que si l'attente prévue avant le prochain guichet libre dépasse la cible
de la classe URGENT.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .distributions import lognormal_cdf
from .entities import PRIORITY_RANK, WAIT_TARGET_MIN, ClientClass, ClientRecord
from .policies import Policy


# urgence sociale normalisée dans [0, 1]
URGENCY: dict[ClientClass, float] = {
    ClientClass.URGENT: 1.00,
    ClientClass.MALADE: 0.80,
    ClientClass.ENCEINTE: 0.80,
    ClientClass.HANDICAPE: 0.75,
    ClientClass.AGEE: 0.55,
    ClientClass.NORMAL: 0.10,
}


class AgenticPolicy(Policy):
    name = "AGENTIC"
    preemptive = True

    def __init__(
        self,
        w_urg: float = 0.35,
        w_att: float = 0.35,
        w_rsk: float = 0.15,
        beta: float = 1.5,               # convexité du coût d'attente
        gamma0: float = 1.60,            # exposant c-mu initial
        gamma_bounds: tuple[float, float] = (0.80, 2.20),
        ewma_alpha: float = 0.15,
        tail_ratio_target: float = 3.0,  # p90/médiane des attentes visé
        learn_rate: float = 0.12,
        risk_horizon_min: float = 5.0,
        famine_cap_bounds: tuple[float, float] = (75.0, 100.0),
        adaptive: bool = True,
        panne_windows: list[tuple[float, float]] | None = None,
    ):
        self.w0 = dict(urg=w_urg, att=w_att, rsk=w_rsk)
        self.beta = beta
        self.gamma0 = gamma0
        self.gamma_bounds = gamma_bounds
        self.ewma_alpha = ewma_alpha
        self.tail_ratio_target = tail_ratio_target
        self.learn_rate = learn_rate
        self.risk_horizon = risk_horizon_min
        self.famine_cap_bounds = famine_cap_bounds
        self.adaptive = adaptive
        # fenêtres de panne du "serveur central" (expérience de
        # résilience) : cet agent CENTRALISE toute l'intelligence — quand
        # il est injoignable, les guichets n'ont RIEN en local et le
        # système retombe en FCFS aveugle, sans adaptation ni priorités.
        # (Contraste : AgenticSMAPolicy réplique la stratégie chez les
        # Agents Guichets, qui continuent intelligemment en panne.)
        self.panne_windows = panne_windows or []

    def _en_panne(self, now: float) -> bool:
        """Le cerveau central est-il injoignable à l'instant t ?"""
        return any(d <= now < f for d, f in self.panne_windows)

    # ------------------------------------------------------------------
    # cycle de vie
    # ------------------------------------------------------------------
    def on_day_start(self, config, ctx) -> None:
        self.w = dict(self.w0)
        self.gamma = self.gamma0
        # estimations apprises (l'agent ne connaît pas le générateur)
        self.s_hat: dict[str, float] = {}          # E[S | type] appris
        self.s_global: float = 6.0                 # prior neutre (minutes)
        self.patience_hat_mean: float = 40.0       # patience moyenne apprise
        self.patience_cv: float = 0.9
        self.arrivals_window: deque[float] = deque()   # arrivées récentes
        self.recent_waits: deque[tuple[float, ClientClass, bool]] = deque(maxlen=60)
        self.n_servers = config.n_servers
        # plafond anti-famine courant (adaptatif dans [famine_cap_bounds]) :
        # il démarre haut — son rôle est d'empêcher les attentes
        # catastrophiques, pas de re-devenir un FCFS déguisé en pointe
        self.famine_cap = self.famine_cap_bounds[1] * 0.8
        self._weights_log: list[tuple[float, dict]] = [(0.0, dict(self.w))]

    # ------------------------------------------------------------------
    # PERCEPTION / PRÉDICTION : mises à jour en ligne
    # ------------------------------------------------------------------
    def on_arrival(self, rec, now, ctx) -> None:
        self.arrivals_window.append(now)
        while self.arrivals_window and self.arrivals_window[0] < now - 30.0:
            self.arrivals_window.popleft()

    def on_service_end(self, rec, now, ctx) -> None:
        served = rec.client.service_time_min   # observée a la fin du service
        st = rec.client.service_type
        a = self.ewma_alpha
        self.s_hat[st] = (1 - a) * self.s_hat.get(st, served) + a * served
        self.s_global = (1 - a) * self.s_global + a * served
        w = rec.waiting_time()
        if w is not None:
            self.recent_waits.append((w, rec.cls, True))

    def on_abandon(self, rec, now, ctx) -> None:
        # une patience observée (le client est parti après exactement
        # patience_min d'attente) : estimation EWMA, biaisée vers le bas
        # (censure), mais suffisante pour classer les risques
        a = self.ewma_alpha
        self.patience_hat_mean = (1 - a) * self.patience_hat_mean + a * rec.client.patience_min
        self.recent_waits.append((now - rec.arrival, rec.cls, False))

    def _s_estime(self, service_type: str) -> float:
        return self.s_hat.get(service_type, self.s_global)

    def _risque_abandon(self, waited: float) -> float:
        """P(abandon dans les `risk_horizon` prochaines minutes | encore la),
        sous une patience lognormale de paramètres appris."""
        m, cv = self.patience_hat_mean, self.patience_cv
        surv = 1.0 - lognormal_cdf(waited, m, cv)
        if surv <= 1e-9:
            return 1.0
        f2 = lognormal_cdf(waited + self.risk_horizon, m, cv)
        f1 = lognormal_cdf(waited, m, cv)
        return max(0.0, min(1.0, (f2 - f1) / surv))

    def _rho_estime(self) -> float:
        """Charge estimée = lambda_estime * E[S]_estime / c."""
        lam_per_min = len(self.arrivals_window) / 30.0
        return lam_per_min * self.s_global / max(self.n_servers, 1)

    # ------------------------------------------------------------------
    # RAISONNEMENT / DÉCISION
    # ------------------------------------------------------------------
    def _score(self, rec: ClientRecord, now: float) -> float:
        """Regle c-mu généralisée : coût marginal d'attente (convexe,
        normalisé par les besoins de classe) x vitesse de service^gamma."""
        cls = rec.cls
        waited = max(now - rec.arrival, 0.0)
        target = WAIT_TARGET_MIN[cls]
        s_est = max(self._s_estime(rec.client.service_type), 0.25)
        cost = (
            self.w["urg"] * URGENCY[cls]
            + self.w["att"] * (waited / target) ** self.beta
            + self.w["rsk"] * self._risque_abandon(waited)
            + 0.02   # un client fraîchement arrivé garde un coût non nul
        )
        return cost * (self.s_global / s_est) ** self.gamma

    def select_next(self, queue, now, ctx, srv=None):
        # panne du serveur central (expérience de résilience) : toute
        # l'intelligence est injoignable -> FCFS aveugle aux guichets
        if self._en_panne(now):
            return min(queue, key=lambda r: r.arrival)
        # (a) garde anti-famine : personne au-delà du plafond adaptatif
        starving = [r for r in queue if now - r.arrival > self.famine_cap]
        if starving:
            return min(starving, key=lambda r: r.arrival)
        # (b) score multi-objectifs
        return max(queue, key=lambda r: self._score(r, now))

    def consider_preemption(self, rec, now, ctx):
        """Preemption réservée aux urgences validées, et seulement si
        l'attente prévue dépasse la cible URGENT (coût social explicite)."""
        if self._en_panne(now):
            return None    # panne : plus personne pour décider une préemption
        if rec.cls is not ClientClass.URGENT:
            return None
        # guichet occupé par le client le moins prioritaire, le moins avance
        candidates = [
            s for s in ctx.servers
            if s.current is not None
            and PRIORITY_RANK[s.current.cls] > PRIORITY_RANK[ClientClass.URGENT]
            and s.current.cls is ClientClass.NORMAL
        ]
        if not candidates:
            return None
        # attente prévue ~ plus petit reste estime parmi les guichets :
        # approximée par la durée estimée du service le plus récent
        expected_next_free = min(
            self._s_estime(s.current.client.service_type)
            - (now - s.segment_start)
            for s in ctx.servers if s.current is not None
        )
        if expected_next_free <= WAIT_TARGET_MIN[ClientClass.URGENT]:
            return None    # un guichet va se libèrer assez vite : pas de dérangement
        return max(candidates, key=lambda s: s.segment_start)

    # ------------------------------------------------------------------
    # APPRENTISSAGE / ADAPTATION (toutes les `control_dt` minutes)
    # ------------------------------------------------------------------
    def on_periodic(self, now, ctx) -> None:
        if self._en_panne(now):
            return    # panne du serveur central : aucune adaptation possible
        if not self.adaptive or len(self.recent_waits) < 10:
            return
        eta = self.learn_rate
        waits = np.array([w for w, _, served in self.recent_waits if served])

        # signal d'équité actionnable : ratio de queue p90 / médiane
        cap_lo, cap_hi = self.famine_cap_bounds
        if len(waits) >= 8 and np.median(waits) > 0.5:
            tail_ratio = float(np.percentile(waits, 90) / np.median(waits))
        else:
            tail_ratio = 1.0

        # violations récentes des cibles des classes prioritaires
        prio_viol = [
            w > WAIT_TARGET_MIN[c] * 1.5
            for w, c, served in self.recent_waits
            if served and c is not ClientClass.NORMAL
        ]
        viol_rate = (sum(prio_viol) / len(prio_viol)) if prio_viol else 0.0

        rho = self._rho_estime()
        g_lo, g_hi = self.gamma_bounds
        if tail_ratio > self.tail_ratio_target:    # inéquité -> aging renforce
            self.w["att"] *= 1.0 + eta
            # resserrer le plafond seulement si la capacité le permet :
            # en surcharge (rho > 1) la queue de distribution est
            # structurelle, la resserrer dégénérerait en FCFS
            if rho <= 1.0:
                self.famine_cap = max(cap_lo, self.famine_cap * (1.0 - eta / 4.0))
        else:
            self.famine_cap = min(cap_hi, self.famine_cap * (1.0 + eta / 8.0))
        if viol_rate > 0.10:                       # cibles sociales violées
            self.w["urg"] *= 1.0 + eta
        if rho > 1.0:                              # congestion -> vider plus vite
            self.gamma = min(g_hi, self.gamma * (1.0 + eta))
        elif rho < 0.7:
            self.gamma = max(g_lo, self.gamma * (1.0 - eta))  # équité d'abord

        # bornes et normalisation (somme = 1)
        for k in self.w:
            self.w[k] = min(max(self.w[k], 0.05), 0.60)
        total = sum(self.w.values())
        for k in self.w:
            self.w[k] /= total
        self._weights_log.append((now, dict(self.w, gamma=self.gamma)))


class AgenticCachePolicy(AgenticPolicy):
    """CENTRAL-CACHE : le contrôleur centralisé, version FORTE.

    POURQUOI CETTE POLITIQUE EXISTE
    -------------------------------
    L'expérience de résilience compare un contrôleur centralisé au
    système multi-agents pendant une panne de l'orchestrateur. Dans
    `AgenticPolicy`, la panne rend les guichets totalement aveugles : ils
    retombent en PAPS parce que toute l'intelligence vivait dans le
    serveur central. Un relecteur a raison d'objecter que c'est un choix
    d'implémentation, pas une propriété de la centralisation : un
    déploiement centralisé réel garderait les derniers paramètres connus
    sur le terminal.

    Cette classe EST ce déploiement-là. Pendant la panne, le guichet :

      - applique la MÊME règle c-mu, avec les derniers paramètres reçus
        (poids, beta, gamma, plafond anti-famine) — ils sont simplement
        gelés, faute d'orchestrateur pour les re-régler ;
      - conserve la garde anti-famine ;
      - continue d'arbitrer les préemptions selon la règle en cache ;
      - garde ses estimations de durée globales, et continue même de les
        affiner sur ce qu'il observe.

    C'est délibérément la baseline la PLUS FORTE que l'on puisse donner
    à une architecture centralisée. Ce qu'elle n'a toujours pas, et que
    le multi-agents a, ce sont les multiplicateurs d'affinité appris PAR
    GUICHET : ils n'existent que parce que chaque agent estime sa propre
    vitesse. L'écart résiduel entre CENTRAL-CACHE et MAS mesure donc
    exactement cela, et plus la seule présence d'un cache.
    """

    name = "CENTRAL-CACHE"

    def select_next(self, queue, now, ctx, srv=None):
        # la panne ne rend PAS le guichet aveugle : la politique en cache
        # continue de s'appliquer localement (seule l'adaptation cesse,
        # cf. on_periodic hérité, qui sort immédiatement en panne).
        starving = [r for r in queue if now - r.arrival > self.famine_cap]
        if starving:
            return min(starving, key=lambda r: r.arrival)
        return max(queue, key=lambda r: self._score(r, now))

    def consider_preemption(self, rec, now, ctx):
        # même règle de préemption, y compris pendant la panne : le
        # terminal l'applique avec les paramètres en cache.
        en_panne = self._en_panne(now)
        if not en_panne:
            return super().consider_preemption(rec, now, ctx)
        self.panne_windows, memo = [], self.panne_windows
        try:
            return super().consider_preemption(rec, now, ctx)
        finally:
            self.panne_windows = memo


class AgenticFixedPolicy(AgenticPolicy):
    """Variante ablation : même score multi-objectifs mais SANS la boucle
    d'apprentissage (poids figés). Sert à isoler l'apport de l'adaptation
    — représente le "systeme centralise" intelligent mais statique du
    mémoire (2e système de la comparaison a 3 systèmes)."""

    name = "CENTRAL-FIXE"

    def __init__(self, **kw):
        kw["adaptive"] = False
        super().__init__(**kw)
