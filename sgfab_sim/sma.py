"""AGENTIC-SMA : le système multi-agents complet (4 agents + bus A2A).

ARCHITECTURE
------------
Alors que la politique AGENTIC (agentic.py) concentre toutes les capacités
dans UN agent orchestrateur, ce module implémente la véritable architecture
multi-agents du mémoire : quatre types d'agents autonomes qui coopèrent
par MESSAGES (bus à sémantique A2A, cf. messaging.py) :

                        +--------------------+
                        |  AgentOrchestrateur |  <- stratégie (poids, gamma,
                        |  (1)               |     plafond anti-famine),
                        +---------+----------+     arbitre des enchères
             CFP/ACCEPT ^         | INFORM (paramètres)
                        |         v
   +--------------+   PROPOSE  +--------------+     +----------------+
   | AgentGuichet |<-----------| AgentGuichet | ... | AgentPredicteur |
   | (x6, enchères|            |              |     | (prévisions,    |
   |  Contract Net)|           +--------------+     |  durées, rho)   |
   +--------------+                                 +----------------+
                        +--------------------+
                        |  AgentValidateur   |  <- valide les demandes de
                        |  (1)               |     priorité (délai réel,
                        +--------------------+     escalade humaine)

Chaque agent possède : ses propres PERCEPTIONS (les messages qu'il reçoit),
son propre ÉTAT (ce qu'il a appris), ses propres DÉCISIONS. Aucun agent ne
lit l'état interne d'un autre : tout passe par le bus — c'est ce qui rend
l'architecture distribuable (chaque agent peut devenir un service réseau
communiquant par le protocole A2A réel) et RÉSILIENTE (un agent en panne
n'empêche pas les autres de fonctionner en mode dégradé).

LE PROTOCOLE D'ATTRIBUTION : CONTRACT NET (Smith, 1980)
-------------------------------------------------------
Quand un guichet se libère, l'attribution du prochain client suit l'appel
d'offres du Contract Net :

  1. le guichet libre envoie REQUEST("guichet_libre") à l'orchestrateur ;
  2. l'orchestrateur présente les clients candidats les plus "coûteux"
     (au sens du coût d'attente multi-objectifs) : CFP(candidats) ;
  3. le guichet répond PROPOSE avec, pour chaque candidat, SON estimation
     de durée de traitement — qui dépend de ses affinités PERSONNELLES,
     qu'il a apprises de sa propre expérience (voir AgentGuichet) ;
  4. l'orchestrateur retient l'offre maximisant coût x vitesse^gamma
     (la règle c-mu généralisée, Van Mieghem 1995) : ACCEPT(client).

Intérêt scientifique : avec des guichetiers HÉTÉROGÈNES (scénario
`goma_heterogene`, module 2 du cahier des charges), l'enchère route les
crédits vers les conseillers et les retraits vers les caissiers — un
avantage structurel qu'AUCUNE politique centralisée aveugle aux
compétences ne peut obtenir. Avec des guichetiers identiques, l'enchère
dégénère exactement en la règle c-mu de l'agent centralisé : le SMA ne
coûte rien quand il n'apporte rien.

L'AGENT VALIDATEUR ACTIF
------------------------
Dans les politiques classiques (et dans AGENTIC), la validation des
priorités est supposée INSTANTANÉE. Ici, elle prend du temps, comme dans
la réalité du module 6 :
  - un client qui déclare une priorité est traité comme NORMAL tant que
    sa pièce justificative n'est pas vérifiée ;
  - la vérification prend quelques minutes (file de travail du
    validateur) ; les cas douteux sont ESCALADÉS à un humain (plus long) ;
  - une fois la décision rendue (INFORM), la priorité devient effective
    (ou la demande est rejetée définitivement — fraude, pièce invalide).
Ce délai est un HANDICAP RÉALISTE que seul le SMA assume : s'il domine
quand même les politiques à validation instantanée, la preuve n'en est
que plus forte. Tous les délais sont déterministes (dérivés de
l'identifiant du client) : la reproductibilité CRN est préservée.

LLM / MCP / A2A
---------------
  - A2A : la sémantique du protocole est implémentée par messaging.py
    (cartes d'agents, performatifs, bus journalisé) — transposable en
    services réseau dans le prototype Django.
  - LLM : `AgenticSMAPolicy(use_llm=True)` délègue le re-réglage
    stratégique de l'orchestrateur à Claude (cf. llm_advisor.LLMStrategist)
    — quelques appels par journée simulée, exclu des benchmarks
    (non déterministe), idéal en démonstration.
  - MCP : le LLMStrategist interagit via des OUTILS types (lire le
    tableau de bord / appliquer des paramètres) — exactement la forme
    d'un serveur MCP ; dans SIGFAB réel, ces deux outils deviennent un
    serveur MCP branché sur l'API Django.

RÉSILIENCE (expérience optionnelle)
-----------------------------------
`panne_orchestrateur=[(t1, t2), ...]` simule des fenêtres de panne
(coupure réseau/électricité, réalité de Goma) : pendant ces fenêtres,
les messages vers l'orchestrateur sont PERDUS (cf. MessageBus.en_panne)
et chaque guichet retombe sur un mode local dégradé : servir le client
le plus ancien parmi ceux qu'il voit (FCFS local) avec les DERNIERS
paramètres connus. Le système continue de fonctionner — dégradé mais
jamais arrêté. C'est la réponse expérimentale à l'exigence de résilience
du mémoire.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .distributions import lognormal_cdf
from .entities import (
    PRIORITY_RANK,
    WAIT_TARGET_MIN,
    ClientClass,
    ClientRecord,
)
from .agentic import URGENCY
from .messaging import AgentCard, Message, MessageBus, Performatif
from .policies import Policy


# ==========================================================================
# AGENT PRÉDICTEUR — "l'Agent Prédicteur" du mémoire (simplifié)
# ==========================================================================
class AgentPredicteur:
    """Maintient les estimations partagées du système, apprises EN LIGNE.

    PERCEPTIONS (messages INFORM reçus) :
      - "arrivee"      : un client vient d'arriver -> fenêtre de flux ;
      - "fin_service"  : durée réelle observée -> EWMA par type ;
      - "abandon"      : patience observée -> EWMA de la patience.

    SERVICES RENDUS (réponses aux REQUEST) :
      - "estimation_duree"  : E[S | type] apprise (PAS la vraie moyenne
        du générateur : l'agent la découvre, contrairement au SJF de
        référence qui reçoit les moyennes exactes) ;
      - "charge"            : rho_estime = lambda_recent x E[S] / c ;
      - "risque_abandon"    : P(abandon dans les 5 min | encore la),
        hasard conditionnel d'une patience lognormale apprise.

    Dans le mémoire, cet agent porte Prophet (tendances) + LSTM (court
    terme). Ici, l'équivalent minimal défendable : EWMA + fenêtre
    glissante — même rôle (prévoir), zéro boîte noire, reproductible.
    """

    def __init__(self, bus: MessageBus, n_servers: int, ewma_alpha: float = 0.15):
        self.bus = bus
        self.n_servers = n_servers
        self.alpha = ewma_alpha
        # --- état appris (personne d'autre n'y a accès directement) ---
        self.s_hat: dict[str, float] = {}      # durée moyenne par type
        self.s_global: float = 6.0             # prior neutre (minutes)
        self.patience_hat: float = 40.0        # patience moyenne apprise
        self.patience_cv: float = 0.9
        self.arrivees: deque[float] = deque()  # instants récents (30 min)
        bus.enregistrer(self, AgentCard(
            nom="predicteur", role="predicteur",
            capacites=("estimation_duree", "charge", "risque_abandon")))

    # -- réception des messages (l'unique porte d'entrée de l'agent) ----
    def recevoir(self, msg: Message):
        if msg.performatif is Performatif.INFORM:
            if msg.sujet == "arrivee":
                # perception du flux : fenêtre glissante de 30 minutes
                self.arrivees.append(msg.t)
                while self.arrivees and self.arrivees[0] < msg.t - 30.0:
                    self.arrivees.popleft()
            elif msg.sujet == "fin_service":
                # apprentissage des durées : lissage exponentiel (EWMA)
                d, st = msg.contenu["duree"], msg.contenu["type_operation"]
                self.s_hat[st] = (1 - self.alpha) * self.s_hat.get(st, d) + self.alpha * d
                self.s_global = (1 - self.alpha) * self.s_global + self.alpha * d
            elif msg.sujet == "abandon":
                # chaque abandon révèle une patience (censure assumée)
                p = msg.contenu["patience_observee"]
                self.patience_hat = (1 - self.alpha) * self.patience_hat + self.alpha * p
            return None

        if msg.performatif is Performatif.REQUEST:
            if msg.sujet == "estimation_duree":
                st = msg.contenu["type_operation"]
                return self.s_hat.get(st, self.s_global)
            if msg.sujet == "charge":
                lam = len(self.arrivees) / 30.0          # clients / minute
                return lam * self.s_global / max(self.n_servers, 1)
            if msg.sujet == "risque_abandon":
                return self._risque(msg.contenu["attente"])
        return None

    def _risque(self, attente: float, horizon: float = 5.0) -> float:
        """P(abandon dans `horizon` min | le client attend encore)."""
        surv = 1.0 - lognormal_cdf(attente, self.patience_hat, self.patience_cv)
        if surv <= 1e-9:
            return 1.0
        delta = (lognormal_cdf(attente + horizon, self.patience_hat, self.patience_cv)
                 - lognormal_cdf(attente, self.patience_hat, self.patience_cv))
        return max(0.0, min(1.0, delta / surv))


# ==========================================================================
# AGENT VALIDATEUR — "l'Agent Validateur" du mémoire, rendu ACTIF
# ==========================================================================
class AgentValidateur:
    """Traite les demandes de priorité avec un DÉLAI réaliste.

    Cycle d'une demande (module 6 du cahier des charges) :
      arrivée du client prioritaire -> INFORM("demande_priorite")
      -> examen de la pièce justificative (3 à 8 min) ;
      -> ~15 % de cas douteux : ESCALADE a un validateur humain (+10 min)
         — c'est "l'apprentissage actif" du mémoire : l'IA ne tranche que
         les cas sûrs et demande l'avis humain sur les autres ;
      -> décision : la priorité devient effective (ou est rejetée).

    DÉTERMINISME : délais et caractère douteux sont dérivés de
    l'identifiant du client (arithmetique modulaire), pas d'un tirage a
    l'exécution -> deux politiques comparées voient exactement les mêmes
    validations aux mêmes instants (compatibilite CRN). L'ISSUE
    (validée/rejetée) vient de la trace (effective_class), la même pour
    toutes les politiques.
    """

    def __init__(self, bus: MessageBus):
        self.bus = bus
        # décisions rendues : cid -> instant à partir duquel la priorité
        # (si accordée) est effective
        self.decision_a: dict[int, float] = {}
        self.n_demandes = 0
        self.n_escalades = 0   # cas confiés à l'humain (KPI de thèse)
        bus.enregistrer(self, AgentCard(
            nom="validateur", role="validateur",
            capacites=("valider_priorite",)))

    def recevoir(self, msg: Message):
        if msg.performatif is Performatif.INFORM and msg.sujet == "demande_priorite":
            cid = msg.contenu["cid"]
            self.n_demandes += 1
            # délai d'examen déterministe : 3 + pseudo-alea(0..5) minutes,
            # dérivé de l'identifiant (7919 est premier -> bon mélange)
            delai = 3.0 + (cid * 7919 % 50) / 10.0
            # ~15 % de cas douteux -> escalade humaine : +10 minutes
            if cid * 6101 % 100 < 15:
                delai += 10.0
                self.n_escalades += 1
            self.decision_a[cid] = msg.t + delai
            return None

        if msg.performatif is Performatif.REQUEST and msg.sujet == "priorite_effective":
            # "ce client beneficie-t-il DÉJÀ de sa priorité à l'instant t ?"
            cid, t = msg.contenu["cid"], msg.t
            return self.decision_a.get(cid, float("inf")) <= t
        return None


# ==========================================================================
# AGENT GUICHET — "les Agents Guichets" du mémoire (x6, autonomes)
# ==========================================================================
class AgentGuichet:
    """Un guichetier autonome qui CONNAÎT SES FORCES et ENCHÉRIT.

    Autonomie réelle :
      - il apprend SES PROPRES affinités : pour chaque type d'opération,
        le ratio EWMA entre SES durées réalisées et l'estimation globale
        du Prédicteur (mult_hat < 1 : "je suis plus rapide que la moyenne
        sur ce type"). Personne ne lui donne cette information : elle
        émerge de son expérience — pas d'oracle ;
      - quand il se libère, c'est LUI qui déclenche l'appel d'offres
        (REQUEST -> orchestrateur) et répond au CFP avec des offres
        fondées sur ses estimations personnelles ;
      - en cas de panne de l'orchestrateur (message perdu), il applique
        son MODE LOCAL DÉGRADÉ : servir le client le plus ancien qu'il
        voit, avec les derniers paramètres connus. Le système ne
        s'arrête jamais — c'est l'argument de résilience du mémoire.
    """

    def __init__(self, bus: MessageBus, sid: int, ewma_alpha: float = 0.25,
                 estimateur: str = "ewma", force_prior: float = 5.0):
        self.bus = bus
        self.sid = sid
        self.nom = f"guichet-{sid}"
        self.alpha = ewma_alpha
        self.estimateur = estimateur      # "ewma" (publie) ou "corrige"
        self.force_prior = force_prior    # k du retrecissement vers 1,0
        # affinités apprises : type_operation -> multiplicateur estime
        # (1.0 au départ : "je me crois dans la moyenne")
        self.mult_hat: dict[str, float] = {}
        # somme et compte des ratios, pour l'estimateur corrige
        self._somme: dict[str, float] = {}
        self._n: dict[str, int] = {}
        # dernière stratégie diffusée par l'orchestrateur, RÉPLIQUÉE
        # localement : c'est elle qui permet au guichet de continuer
        # intelligemment pendant une panne de l'orchestrateur
        self.derniere_strategie: dict | None = None
        bus.enregistrer(self, AgentCard(
            nom=self.nom, role="guichet",
            capacites=("servir_client", "estimer_duree_perso")))

    def recevoir(self, msg: Message):
        # réplication de la stratégie (INFORM périodique de
        # l'orchestrateur) — la clé du mode dégradé résilient
        if msg.performatif is Performatif.INFORM and msg.sujet == "strategie":
            self.derniere_strategie = dict(msg.contenu)
            return None

        # apprentissage de ses affinités à chaque service terminé :
        # ratio = duree_que_j_ai_realisee / estimation_globale_du_predicteur
        if msg.performatif is Performatif.INFORM and msg.sujet == "ma_fin_service":
            st = msg.contenu["type_operation"]
            ratio = msg.contenu["duree_realisee"] / max(msg.contenu["estimation_globale"], 0.25)
            if self.estimateur == "fige":
                # ABLATION : la competence n'est jamais apprise, mult_hat
                # reste a 1,0. L'offre du guichet devient alors identique
                # a l'index central. Tout ecart restant avec MAO ne peut
                # donc PAS venir de la competence auto-estimee.
                self.mult_hat[st] = 1.0
            elif self.estimateur == "ewma":
                # ESTIMATEUR PUBLIE. Deux defauts, tous deux verifiables :
                # une EWMA a alpha=0,25 a une fenetre effective d'environ
                # quatre observations QUEL QUE SOIT le nombre de donnees
                # accumulees, donc sa variance ne decroit jamais ; et elle
                # n'est pas retrecie vers 1, donc deux services suffisent a
                # produire un multiplicateur extreme.
                self.mult_hat[st] = ((1 - self.alpha) * self.mult_hat.get(st, 1.0)
                                     + self.alpha * ratio)
            else:
                # ESTIMATEUR CORRIGE. Le vrai multiplicateur est CONSTANT
                # sur la journee : une moyenne courante utilise donc toute
                # l'information (variance en sigma^2/n) la ou l'EWMA en
                # jette l'essentiel. La moyenne arithmetique des ratios est
                # de surcroit sans biais pour le multiplicateur, puisque
                # E[X_i / m] = mult quand m est la moyenne de reference.
                # Le retrecissement vers 1,0 par n/(n+k) est le remede
                # standard au petit echantillon : un guichet qui n'a vu
                # qu'un seul credit ne se croit pas specialiste.
                self._somme[st] = self._somme.get(st, 0.0) + ratio
                self._n[st] = self._n.get(st, 0) + 1
                n = self._n[st]
                brut = self._somme[st] / n
                poids = n / (n + self.force_prior)
                self.mult_hat[st] = 1.0 + poids * (brut - 1.0)
            return None

        # réponse à un CFP : pour chaque candidat, MON estimation de durée
        # = estimation globale du Prédicteur x MON multiplicateur appris
        if msg.performatif is Performatif.CFP and msg.sujet == "attribution_client":
            offres = {}
            for cand in msg.contenu["candidats"]:
                st = cand["type_operation"]
                duree_perso = cand["estimation_globale"] * self.mult_hat.get(st, 1.0)
                offres[cand["cid"]] = duree_perso
            return offres     # PROPOSE (retour direct = réponse au CFP)
        return None


# ==========================================================================
# AGENT ORCHESTRATEUR — recentré sur le STRATÉGIQUE
# ==========================================================================
class AgentOrchestrateur:
    """Ne choisit plus chaque client : il fixe la STRATÉGIE et ARBITRE.

    Trois responsabilités :
      1. STRATÉGIE : les mêmes lois d'adaptation validées pour AGENTIC
         (gamma monte en congestion, vieillissement renforce si le ratio
         de queue dérape, poids d'urgence renforce si les cibles sociales
         sont violées) — réglées toutes les 10 min à partir des KPI que
         les autres agents lui rapportent ;
      2. ARBITRAGE des enchères Contract Net : il présente les candidats
         (shortlist des coûts d'attente les plus élevés), reçoit les
         offres du guichet libre et retient coût x vitesse^gamma ;
      3. GARDE ANTI-FAMINE : quiconque dépasse le plafond est attribué
         d'office (le plus ancien d'abord), sans enchère.

    Il peut déléguer le point 1 a un LLM (Claude) via LLMStrategist —
    voir AgenticSMAPolicy(use_llm=True).
    """

    def __init__(self, bus: MessageBus, params: dict):
        self.bus = bus
        # paramètres stratégiques (les mêmes que AGENTIC, mêmes défauts)
        self.w = dict(params["w0"])              # {urg, att, rsk}
        self.beta = params["beta"]
        self.gamma = params["gamma0"]
        self.gamma_bounds = params["gamma_bounds"]
        self.famine_cap = params["famine_cap_bounds"][1] * 0.8
        self.famine_cap_bounds = params["famine_cap_bounds"]
        self.tail_ratio_target = params["tail_ratio_target"]
        self.eta = params["learn_rate"]
        # KPI glissants rapportés par les guichets (via la façade)
        self.recent_waits: deque[tuple[float, ClientClass, bool]] = deque(maxlen=60)
        self.journal_strategie: list[tuple[float, dict]] = []
        bus.enregistrer(self, AgentCard(
            nom="orchestrateur", role="orchestrateur",
            capacites=("arbitrer_encheres", "fixer_strategie")))

    # -- coût d'attente multi-objectifs d'un client (sans le facteur mu) --
    def _cout(self, rec: ClientRecord, cls_effective: ClientClass,
              now: float, risque: float) -> float:
        attente = max(now - rec.arrival, 0.0)
        cible = WAIT_TARGET_MIN[cls_effective]
        return (self.w["urg"] * URGENCY[cls_effective]
                + self.w["att"] * (attente / cible) ** self.beta
                + self.w["rsk"] * risque
                + 0.02)   # coût plancher : un nouvel arrivé n'est pas "gratuit"

    def recevoir(self, msg: Message):
        # un guichet s'est libéré : on orchestre l'appel d'offres complet
        if msg.performatif is Performatif.REQUEST and msg.sujet == "guichet_libre":
            return self._arbitrer(msg)
        # KPI rapporté (attente d'un client servi/abandonne)
        if msg.performatif is Performatif.INFORM and msg.sujet == "kpi_attente":
            self.recent_waits.append((msg.contenu["attente"],
                                      msg.contenu["classe"],
                                      msg.contenu["servi"]))
            return None
        return None

    def _arbitrer(self, msg: Message):
        """Etapes 2-4 du Contract Net (cf. docstring du module)."""
        candidats = msg.contenu["candidats"]   # [(rec, cls_eff, risque, s_hat)]
        if not candidats:
            return None
        now = msg.t

        # GARDE ANTI-FAMINE d'abord : au-delà du plafond, pas d'enchère —
        # le plus ancien est servi, point. (Équité dure, promesse de thèse.)
        affames = [c for c in candidats if now - c["rec"].arrival > self.famine_cap]
        if affames:
            return min(affames, key=lambda c: c["rec"].arrival)["rec"]

        # CFP au guichet libre : il répond avec SES durées estimées
        offres = self.bus.send(Message(
            now, "orchestrateur", msg.contenu["guichet"], Performatif.CFP,
            "attribution_client",
            {"candidats": [{"cid": c["rec"].client.cid,
                            "type_operation": c["rec"].client.service_type,
                            "estimation_globale": c["s_hat"]}
                           for c in candidats]}))

        # panne du guichet ? (ne devrait pas arriver : c'est lui qui a
        # demande) — repli : plus ancien d'abord
        if offres is None:
            return min(candidats, key=lambda c: c["rec"].arrival)["rec"]

        # décision : maximiser cout_d_attente x vitesse_du_guichet^gamma
        # (= règle c-mu généralisée ou mu est PERSONNEL au guichetier)
        def score(c):
            duree_offerte = max(offres.get(c["rec"].client.cid, c["s_hat"]), 0.25)
            cout = self._cout(c["rec"], c["cls_eff"], now, c["risque"])
            return cout * (1.0 / duree_offerte) ** self.gamma

        gagnant = max(candidats, key=score)
        # ACCEPT journalisé (audit : pourquoi ce client a-t-il été servi ?)
        self.bus.send(Message(now, "orchestrateur", msg.contenu["guichet"],
                              Performatif.ACCEPT, "attribution_client",
                              {"cid": gagnant["rec"].client.cid}))
        return gagnant["rec"]

    # -- adaptation stratégique (toutes les 10 min, comme AGENTIC) -------
    def adapter(self, now: float, rho: float) -> None:
        if len(self.recent_waits) < 10:
            return
        waits = np.array([w for w, _, servi in self.recent_waits if servi])
        cap_lo, cap_hi = self.famine_cap_bounds
        g_lo, g_hi = self.gamma_bounds

        # signal d'équité actionnable : ratio de queue p90 / médiane
        if len(waits) >= 8 and np.median(waits) > 0.5:
            tail = float(np.percentile(waits, 90) / np.median(waits))
        else:
            tail = 1.0
        # violations des cibles des classes prioritaires
        viol = [w > 1.5 * WAIT_TARGET_MIN[c] for w, c, servi in self.recent_waits
                if servi and c is not ClientClass.NORMAL]
        taux_viol = sum(viol) / len(viol) if viol else 0.0

        if tail > self.tail_ratio_target:
            self.w["att"] *= 1.0 + self.eta
            if rho <= 1.0:   # resserrer le plafond seulement hors surcharge
                self.famine_cap = max(cap_lo, self.famine_cap * (1 - self.eta / 4))
        else:
            self.famine_cap = min(cap_hi, self.famine_cap * (1 + self.eta / 8))
        if taux_viol > 0.10:
            self.w["urg"] *= 1.0 + self.eta
        if rho > 1.0:                      # congestion -> vider la file
            self.gamma = min(g_hi, self.gamma * (1 + self.eta))
        elif rho < 0.7:                    # hors pointe -> équité d'abord
            self.gamma = max(g_lo, self.gamma * (1 - self.eta))

        # bornes + normalisation (somme des poids = 1)
        for k in self.w:
            self.w[k] = min(max(self.w[k], 0.05), 0.60)
        tot = sum(self.w.values())
        for k in self.w:
            self.w[k] /= tot
        self.journal_strategie.append((now, dict(self.w, gamma=self.gamma,
                                                 famine_cap=self.famine_cap)))
        self.diffuser_strategie(now)

    def diffuser_strategie(self, now: float) -> None:
        """Réplique la stratégie courante chez tous les Agents Guichets
        (INFORM). C'est le mécanisme de RÉSILIENCE : si l'orchestrateur
        devient injoignable (panne réseau/électricité), chaque guichet
        possède la dernière stratégie connue et continue de servir
        intelligemment en local — dégradé, jamais arrêté."""
        contenu = {"w": dict(self.w), "beta": self.beta, "gamma": self.gamma,
                   "famine_cap": self.famine_cap}
        for nom in self.bus.par_role("guichet"):
            self.bus.send(Message(now, "orchestrateur", nom,
                                  Performatif.INFORM, "strategie", contenu))


# ==========================================================================
# LA FAÇADE : AgenticSMAPolicy — branche le SMA sur le moteur DES
# ==========================================================================
class AgenticSMAPolicy(Policy):
    """Adaptateur entre le moteur de simulation et le monde des agents.

    Le moteur (engine.py) parle en "hooks" (on_arrival, select_next...) ;
    les agents parlent en messages. Cette façade traduit les uns en les
    autres — dans le prototype réel, ce rôle revient à l'API Django qui
    publie les événements aux services d'agents.

    IMPORTANT (honnêteté expérimentale) : le SMA assume DEUX handicaps
    par rapport aux politiques de référence :
      1. la validation des priorités prend du temps (Validateur actif) —
         les autres politiques valident instantanément ;
      2. les durées sont apprises, jamais lues dans le générateur (SJF,
         lui, reçoit les moyennes exactes).
    S'il gagne malgré cela, la supériorité est robuste.
    """

    name = "AGENTIC-SMA"
    preemptive = True

    def __init__(
        self,
        # mêmes défauts stratégiques que AGENTIC (calibrés précédemment)
        w_urg: float = 0.35, w_att: float = 0.35, w_rsk: float = 0.15,
        beta: float = 1.5, gamma0: float = 1.60,
        gamma_bounds: tuple[float, float] = (0.80, 2.20),
        tail_ratio_target: float = 3.0, learn_rate: float = 0.12,
        famine_cap_bounds: tuple[float, float] = (75.0, 100.0),
        shortlist_k: int = 8,          # nb de candidats présentés au CFP
        validation_active: bool = True, # Validateur actif (délais réels)
        use_llm: bool = False,          # stratégie déléguée a Claude (démo)
        panne_orchestrateur: list[tuple[float, float]] | None = None,
        anticipation: bool = False,     # affectation différée (préenregistrée)
        estimateur: str = "ewma",       # "ewma" (publié) ou "corrige"
        competence_apprise: bool = True, # False = ablation P4 (m_hat figés à 1)
        force_prior: float = 5.0,       # kappa du rétrécissement (valeur publiée)
    ):
        self.params = dict(w0=dict(urg=w_urg, att=w_att, rsk=w_rsk),
                           beta=beta, gamma0=gamma0, gamma_bounds=gamma_bounds,
                           tail_ratio_target=tail_ratio_target,
                           learn_rate=learn_rate,
                           famine_cap_bounds=famine_cap_bounds)
        self.shortlist_k = shortlist_k
        self.validation_active = validation_active
        self.use_llm = use_llm
        self.panne_orchestrateur = panne_orchestrateur or []
        self.anticipation = anticipation
        self.estimateur = estimateur
        self.competence_apprise = competence_apprise
        self.force_prior = force_prior
        self._strategist = None    # LLMStrategist, créé au premier besoin

    # ------------------------------------------------------------------
    # mise en place du SMA au début de chaque journée simulée
    # ------------------------------------------------------------------
    def on_day_start(self, config, ctx) -> None:
        self._cessions: dict[int, int] = {}   # anti-famine de la cession
        self._n_cessions = 0                  # combien de fois elle s'est déclenchée
        self._n_cessions_vues = 0             # combien de fois elle a été envisagée
        self.bus = MessageBus()
        self.predicteur = AgentPredicteur(self.bus, config.n_servers)
        self.validateur = AgentValidateur(self.bus)
        self.orchestrateur = AgentOrchestrateur(self.bus, self.params)
        self.guichets = [AgentGuichet(self.bus, s.sid, estimateur=self.estimateur,
                                      force_prior=self.force_prior)
                         for s in ctx.servers]
        # diffusion initiale de la stratégie : dès l'ouverture, chaque
        # guichet possède une copie locale (préparation à la résilience)
        self.orchestrateur.diffuser_strategie(0.0)
        if self.use_llm and self._strategist is None:
            # import tardif : le SDK anthropic n'est requis qu'en mode LLM
            from .llm_advisor import LLMStrategist
            self._strategist = LLMStrategist()

    # -- panne simulée : l'orchestrateur est-il joignable à l'instant t ? --
    def _orchestrateur_joignable(self, now: float) -> bool:
        for debut, fin in self.panne_orchestrateur:
            if debut <= now < fin:
                self.bus.en_panne.add("orchestrateur")
                return False
        self.bus.en_panne.discard("orchestrateur")
        return True

    # ------------------------------------------------------------------
    # traduction des événements du moteur en messages inter-agents
    # ------------------------------------------------------------------
    def on_arrival(self, rec, now, ctx) -> None:
        # le flux d'arrivée intéresse le Prédicteur...
        self.bus.send(Message(now, "moteur", "predicteur",
                              Performatif.INFORM, "arrivee", {}))
        # ...et toute demande de priorité ouvre un dossier chez le Validateur
        if self.validation_active and rec.client.client_class is not ClientClass.NORMAL:
            self.bus.send(Message(now, "moteur", "validateur",
                                  Performatif.INFORM, "demande_priorite",
                                  {"cid": rec.client.cid}))

    def on_service_end(self, rec, now, ctx) -> None:
        st = rec.client.service_type
        estimation = self.bus.send(Message(now, "moteur", "predicteur",
                                           Performatif.REQUEST, "estimation_duree",
                                           {"type_operation": st})) or 6.0
        # le Prédicteur apprend la durée globale...
        self.bus.send(Message(now, "moteur", "predicteur",
                              Performatif.INFORM, "fin_service",
                              {"duree": rec.client.service_time_min,
                               "type_operation": st}))
        # ...et LE guichetier concerne apprend SON affinité personnelle
        # (durée réalisée = durée effective, compétences comprises)
        duree_realisee = now - rec.first_start if rec.first_start is not None \
            else rec.client.service_time_min
        if rec.server_id is not None:
            self.bus.send(Message(now, "moteur", f"guichet-{rec.server_id}",
                                  Performatif.INFORM, "ma_fin_service",
                                  {"type_operation": st,
                                   "duree_realisee": duree_realisee,
                                   "estimation_globale": estimation}))
        # KPI rapporté à l'orchestrateur (pour son adaptation)
        w = rec.waiting_time()
        if w is not None:
            self.bus.send(Message(now, "moteur", "orchestrateur",
                                  Performatif.INFORM, "kpi_attente",
                                  {"attente": w, "classe": self._cls_effective(rec, now),
                                   "servi": True}))

    def on_abandon(self, rec, now, ctx) -> None:
        self.bus.send(Message(now, "moteur", "predicteur",
                              Performatif.INFORM, "abandon",
                              {"patience_observee": rec.client.patience_min}))
        self.bus.send(Message(now, "moteur", "orchestrateur",
                              Performatif.INFORM, "kpi_attente",
                              {"attente": now - rec.arrival,
                               "classe": self._cls_effective(rec, now),
                               "servi": False}))

    # ------------------------------------------------------------------
    # classe effective d'un client = décision du Validateur ACTIF
    # ------------------------------------------------------------------
    def _cls_effective(self, rec: ClientRecord, now: float) -> ClientClass:
        """NORMAL tant que la priorité n'est pas validée ; ensuite la
        classe accordée par la trace (qui peut être NORMAL si rejetée)."""
        if not self.validation_active:
            return rec.cls
        if rec.client.client_class is ClientClass.NORMAL:
            return ClientClass.NORMAL
        ok = self.bus.send(Message(now, "moteur", "validateur",
                                   Performatif.REQUEST, "priorite_effective",
                                   {"cid": rec.client.cid}))
        return rec.cls if ok else ClientClass.NORMAL

    # ------------------------------------------------------------------
    # ATTRIBUTION D'UN CLIENT : l'appel d'offres Contract Net
    # ------------------------------------------------------------------
    def select_next(self, queue, now, ctx, srv=None):
        nom_guichet = f"guichet-{srv.sid}" if srv is not None else "guichet-0"

        # MODE DÉGRADÉ : orchestrateur injoignable (panne réseau,
        # coupure électricité) -> le guichet continue EN LOCAL avec la
        # dernière stratégie répliquée + ses propres connaissances
        # (Prédicteur et Validateur restent joignables). Le système est
        # dégradé — plus d'adaptation ni d'arbitrage global — mais
        # jamais arrêté : c'est l'argument de résilience du mémoire.
        if not self._orchestrateur_joignable(now):
            return self._mode_degrade(queue, now, srv)

        # GARDE ANTI-FAMINE, SUR LA FILE ENTIERE.
        # Elle etait auparavant verifiee dans _arbitrer, donc seulement
        # sur la shortlist : au-dela de K, un client pouvait depasser le
        # plafond sans que personne ne le voie. La garantie d'equite
        # annoncee ("aucun client au-dela du plafond") n'etait donc pas
        # tenue, et le MAS laissait attendre plus longtemps que l'agent
        # centralise, qui lui la verifie sur toute la file. On la remonte
        # ici pour que les deux architectures offrent EXACTEMENT la meme
        # garantie, faute de quoi leur comparaison est confondue.
        affames = [r for r in queue
                   if now - r.arrival > self.orchestrateur.famine_cap]
        if affames:
            return min(affames, key=lambda r: r.arrival)

        # préparation des candidats : shortlist par le SCORE COMPLET
        # (coût d'attente x vitesse^gamma, sur les estimations GLOBALES
        # du Prédicteur). Présélectionner par le coût seul écarterait les
        # opérations courtes peu attendues et perdrait tout l'avantage
        # d'efficacité de la règle c-mu ; avec le score complet, la
        # shortlist reproduit la présélection de l'agent centralisé, et
        # l'enchère du guichet la RAFFINE ensuite avec ses multiplicateurs
        # personnels appris (là où les compétences font la différence).
        # Limiter à K candidats borne aussi le trafic de messages — dans
        # un déploiement réel, on ne diffuse pas 80 dossiers par enchère.
        gamma = self.orchestrateur.gamma
        candidats = []
        for rec in queue:
            cls_eff = self._cls_effective(rec, now)
            risque = self.bus.send(Message(now, "moteur", "predicteur",
                                           Performatif.REQUEST, "risque_abandon",
                                           {"attente": now - rec.arrival})) or 0.0
            s_hat = self.bus.send(Message(now, "moteur", "predicteur",
                                          Performatif.REQUEST, "estimation_duree",
                                          {"type_operation": rec.client.service_type})) or 6.0
            candidats.append({"rec": rec, "cls_eff": cls_eff,
                              "risque": risque, "s_hat": s_hat})
        candidats.sort(
            key=lambda c: (self.orchestrateur._cout(c["rec"], c["cls_eff"], now,
                                                    c["risque"])
                           * (1.0 / max(c["s_hat"], 0.25)) ** gamma),
            reverse=True)
        candidats = candidats[: self.shortlist_k]

        # REQUEST du guichet libre -> arbitrage complet par l'orchestrateur
        gagnant = self.bus.send(Message(now, nom_guichet, "orchestrateur",
                                        Performatif.REQUEST, "guichet_libre",
                                        {"guichet": nom_guichet,
                                         "candidats": candidats}))
        if gagnant is None:
            return min(queue, key=lambda r: r.arrival)   # arbitrage échoué

        # ---- affectation différée avec anticipation (facultative) -----
        # Le guichet libre peut CÉDER le gagnant à un collègue occupé
        # mieux apparié, s'il se libère assez tôt pour que l'attente
        # supplémentaire coûte moins que la durée de service économisée.
        # Règle préenregistrée, voir _encadrant/preregistration/.
        if self.anticipation and srv is not None and len(queue) >= 2:
            cede = self._ceder_a_mieux_appariee(gagnant, now, ctx, srv, queue)
            if cede is not None:
                return cede
        return gagnant

    def _ceder_a_mieux_appariee(self, gagnant, now, ctx, srv, queue):
        """Retourne le client de repli si `gagnant` est cédé, sinon None.

        Condition de cession (spécifiée avant toute mesure) :
            gain_m = S(type) * (m_hat[k][type] - m_hat[m][type])
            r_m    = temps de service restant estimé du guichet m
            céder  <=>  il existe m occupé tel que gain_m > r_m
        """
        self._n_cessions_vues = getattr(self, "_n_cessions_vues", 0) + 1
        # garde anti-famine : on ne fait jamais attendre un client déjà
        # au-delà du plafond, et jamais plus de deux fois le même.
        if now - gagnant.arrival > self.orchestrateur.famine_cap:
            return None
        if self._cessions.get(id(gagnant), 0) >= 3:
            return None

        st = gagnant.client.service_type
        s_hat = self.bus.send(Message(now, "moteur", "predicteur",
                                      Performatif.REQUEST, "estimation_duree",
                                      {"type_operation": st})) or 6.0
        moi = self.guichets[srv.sid]
        mult_moi = moi.mult_hat.get(st, 1.0) if self.competence_apprise else 1.0

        meilleur = None
        for s_autre in ctx.servers:
            if s_autre.current is None or s_autre.sid == srv.sid:
                continue
            g_autre = self.guichets[s_autre.sid]
            mult_autre = (g_autre.mult_hat.get(st, 1.0)
                          if self.competence_apprise else 1.0)
            gain = s_hat * (mult_moi - mult_autre)
            if gain <= 0:
                continue
            # temps restant estimé du service en cours chez l'autre
            st_en_cours = s_autre.current.client.service_type
            duree_prevue = (self.bus.send(Message(
                now, "moteur", "predicteur", Performatif.REQUEST,
                "estimation_duree", {"type_operation": st_en_cours})) or 6.0)
            if self.competence_apprise:
                duree_prevue *= g_autre.mult_hat.get(st_en_cours, 1.0)
            reste = max(0.0, duree_prevue - (now - s_autre.segment_start))
            if gain > reste:
                meilleur = s_autre
                break
        if meilleur is None:
            return None

        # repli : le meilleur client suivant pour MOI, hors le cédé
        reste_file = [r for r in queue if r is not gagnant]
        if not reste_file:
            return None
        self._cessions[id(gagnant)] = self._cessions.get(id(gagnant), 0) + 1
        self._n_cessions += 1
        gamma = self.orchestrateur.gamma
        def score(rec):
            cls_eff = self._cls_effective(rec, now)
            risque = self.bus.send(Message(now, "moteur", "predicteur",
                                           Performatif.REQUEST, "risque_abandon",
                                           {"attente": now - rec.arrival})) or 0.0
            sh = self.bus.send(Message(now, "moteur", "predicteur",
                                       Performatif.REQUEST, "estimation_duree",
                                       {"type_operation": rec.client.service_type})) or 6.0
            if self.competence_apprise:
                sh *= moi.mult_hat.get(rec.client.service_type, 1.0)
            return (self.orchestrateur._cout(rec, cls_eff, now, risque)
                    * (1.0 / max(sh, 0.25)) ** gamma)
        return max(reste_file, key=score)

    # ------------------------------------------------------------------
    # MODE DÉGRADÉ : décision locale du guichet pendant une panne
    # ------------------------------------------------------------------
    def _mode_degrade(self, queue, now, srv):
        """Le guichet décide SEUL, avec ce qu'il possède localement :

        - la dernière stratégie répliquée par l'orchestrateur (poids,
          beta, gamma, plafond anti-famine) — reçue par INFORM avant la
          panne ;
        - ses propres multiplicateurs d'affinité appris (mult_hat) ;
        - le Prédicteur et le Validateur, eux, restent joignables (seul
          l'orchestrateur est en panne dans ce scénario).

        C'est la différence structurelle avec un système CENTRALISÉ : là,
        toute l'intelligence vit dans le serveur central — quand il tombe,
        les guichets n'ont RIEN en local et retombent en FCFS aveugle
        (cf. AgenticPolicy(panne_windows=...) pour la contre-expérience).
        Sans stratégie répliquée (panne avant la première diffusion), le
        guichet applique le repli ultime : le plus ancien d'abord."""
        guichet = self.guichets[srv.sid] if srv is not None else self.guichets[0]
        strat = guichet.derniere_strategie
        if strat is None:
            return min(queue, key=lambda r: r.arrival)

        # garde anti-famine locale (plafond de la dernière stratégie)
        affames = [r for r in queue if now - r.arrival > strat["famine_cap"]]
        if affames:
            return min(affames, key=lambda r: r.arrival)

        # règle c-mu locale : coût (stratégie répliquée) x vitesse
        # PERSONNELLE (estimation globale du Prédicteur x mon affinité)
        def score_local(rec):
            cls_eff = self._cls_effective(rec, now)
            attente = max(now - rec.arrival, 0.0)
            risque = self.bus.send(Message(now, guichet.nom, "predicteur",
                                           Performatif.REQUEST, "risque_abandon",
                                           {"attente": attente})) or 0.0
            s_hat = self.bus.send(Message(now, guichet.nom, "predicteur",
                                          Performatif.REQUEST, "estimation_duree",
                                          {"type_operation": rec.client.service_type})) or 6.0
            duree_perso = max(s_hat * guichet.mult_hat.get(
                rec.client.service_type, 1.0), 0.25)
            cout = (strat["w"]["urg"] * URGENCY[cls_eff]
                    + strat["w"]["att"] * (attente / WAIT_TARGET_MIN[cls_eff]) ** strat["beta"]
                    + strat["w"]["rsk"] * risque
                    + 0.02)
            return cout * (1.0 / duree_perso) ** strat["gamma"]

        return max(queue, key=score_local)

    # ------------------------------------------------------------------
    # préemption : même règle parcimonieuse qu'AGENTIC (urgences validées)
    # ------------------------------------------------------------------
    def consider_preemption(self, rec, now, ctx):
        if self._cls_effective(rec, now) is not ClientClass.URGENT:
            return None
        candidates = [s for s in ctx.servers
                      if s.current is not None
                      and s.current.cls is ClientClass.NORMAL]
        if not candidates:
            return None
        s_min = min(
            (self.bus.send(Message(now, "moteur", "predicteur",
                                   Performatif.REQUEST, "estimation_duree",
                                   {"type_operation": s.current.client.service_type})) or 6.0)
            - (now - s.segment_start)
            for s in ctx.servers if s.current is not None)
        if s_min <= WAIT_TARGET_MIN[ClientClass.URGENT]:
            return None   # un guichet se libère bientôt : pas de dérangement
        return max(candidates, key=lambda s: s.segment_start)

    # ------------------------------------------------------------------
    # tic stratégique (10 min) : adaptation classique OU déléguée au LLM
    # ------------------------------------------------------------------
    def on_periodic(self, now, ctx) -> None:
        if not self._orchestrateur_joignable(now):
            return    # orchestrateur en panne : pas d'adaptation possible
        rho = self.bus.send(Message(now, "moteur", "predicteur",
                                    Performatif.REQUEST, "charge", {})) or 0.0
        self.orchestrateur.adapter(now, rho)
        # supervision LLM optionnelle, à cadence lente : le stratège Claude
        # relit le tableau de bord (outil de lecture) et re-règle
        # l'orchestrateur (outil d'écriture borné) — cf. llm_advisor.py
        if self.use_llm and self._strategist is not None:
            waits = np.array([w for w, _, servi in
                              self.orchestrateur.recent_waits if servi])
            kpis = {
                "minute_de_la_journee": round(now, 1),
                "charge_estimee_rho": round(rho, 2),
                "attente_mediane_min": round(float(np.median(waits)), 1) if len(waits) else 0,
                "attente_p90_min": round(float(np.percentile(waits, 90)), 1) if len(waits) >= 5 else 0,
                "clients_recents": len(self.orchestrateur.recent_waits),
                "escalades_humaines_validateur": self.validateur.n_escalades,
            }
            self._strategist.superviser(self.orchestrateur, kpis, now)
