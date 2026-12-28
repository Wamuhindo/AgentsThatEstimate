"""Couche de communication inter-agents — sémantique A2A (Agent2Agent).

POURQUOI CE MODULE ?
--------------------
Dans un vrai système multi-agents (SMA), les agents ne s'appellent pas
directement comme des fonctions : ils échangent des MESSAGES types via un
canal de communication. C'est ce qui rend le système :
  - auditable  : chaque décision laisse une trace de messages ;
  - découplé   : un agent peut tomber en panne sans casser les autres
                 (base de l'expérience de résilience) ;
  - distribuable : le même code peut demain tourner en services séparés.

CORRESPONDANCE AVEC LE PROTOCOLE A2A (Agent2Agent, Google/Linux Foundation
2025) — à citer au chapitre 3 du mémoire :

  Concept A2A réel              | Ici (simulateur, en mémoire)
  ------------------------------|--------------------------------------
  Agent Card (carte de visite   | classe AgentCard (nom, rôle,
  publiée pour la découverte)   | capacités déclarées)
  Message / Task (échanges      | classe Message avec performatif
  types entre agents)           | (INFORM, CFP, PROPOSE, ACCEPT...)
  Transport HTTP/JSON-RPC       | remise directe en mémoire (bus)
  Découverte des agents         | MessageBus.annuaire (cartes publiées)

Les PERFORMATIFS (types d'actes de langage) reprennent le standard FIPA-ACL
utilise dans la littérature SMA, en particulier ceux du protocole
Contract Net (Smith, 1980) employé pour l'attribution des clients :

  CFP     "Call For Proposals" : appel d'offres (l'enchérisseur demande
          des propositions aux agents capables) ;
  PROPOSE réponse à un CFP : une offre chiffrée ;
  ACCEPT  attribution du marché à l'offre retenue ;
  INFORM  transmission d'information (état, prévision, événement) ;
  REQUEST demande d'action ou de service.

NOTE DE REPRODUCTIBILITÉ : la remise des messages est SYNCHRONE et
DÉTERMINISTE (ordre d'envoi = ordre de traitement). C'est indispensable
pour la comparaison scientifique des politiques (mêmes graines => mêmes
résultats). Un transport réseau asynchrone introduirait un aléa de
latence non contrôle — c'est le prototype réel qui l'assumera, pas le
simulateur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Performatif(str, Enum):
    """Actes de langage FIPA-ACL utilisés par nos agents."""

    INFORM = "inform"      # je te transmets une information
    REQUEST = "request"    # je te demande de faire quelque chose
    CFP = "cfp"            # appel d'offres (Contract Net, étape 1)
    PROPOSE = "propose"    # offre en réponse à un CFP (étape 2)
    ACCEPT = "accept"      # offre retenue (étape 3)
    REJECT = "reject"      # offre écartée


@dataclass(frozen=True)
class AgentCard:
    """Carte de visite d'un agent — équivalent de l'« Agent Card » A2A.

    Publiée dans l'annuaire du bus à l'enregistrement : les autres agents
    peuvent découvrir qui existe et ce que chacun sait faire, sans
    dépendance de code directe."""

    nom: str                 # identifiant unique, ex. "guichet-3"
    role: str                # ex. "guichet", "predicteur", "orchestrateur"
    capacites: tuple = ()    # ex. ("servir_client", "estimer_duree")


@dataclass
class Message:
    """Un message inter-agents (équivalent d'un Message/Task A2A).

    Champs minimaux mais suffisants pour l'audit :
      - t            : instant simulé de l'envoi (minutes) ;
      - expediteur / destinataire : noms d'AgentCard ("*" = diffusion) ;
      - performatif  : l'intention (cf. Performatif) ;
      - sujet        : de quoi on parle (ex. "guichet_libre", "prevision") ;
      - contenu      : la charge utile (dict JSON-serialisable).
    """

    t: float
    expediteur: str
    destinataire: str
    performatif: Performatif
    sujet: str
    contenu: dict = field(default_factory=dict)


class MessageBus:
    """Bus de messages : annuaire + remise + journal.

    C'est l'unique canal par lequel les agents du SMA communiquent.
    La remise est synchrone : `send()` invoque immédiatement la méthode
    `recevoir(message)` du destinataire et retourne son éventuelle
    réponse — un « appel de tâche » A2A condensé en un aller-retour.

    Le JOURNAL conserve chaque message : c'est la matière première de
    l'auditabilite (on peut rejouer et expliquer chaque décision), et un
    artefact de thèse en soi (statistiques de communication du SMA).
    """

    def __init__(self, journaliser: bool = True):
        self.annuaire: dict[str, object] = {}    # nom -> agent (recevoir())
        self.cartes: dict[str, AgentCard] = {}   # nom -> carte publiée
        self.journal: list[Message] = []
        self.n_messages: int = 0            # compteur toujours actif (coût de communication)
        self.n_par_performatif: dict = {}
        self.journaliser = journaliser
        # pannes simulées : agents temporairement injoignables
        # (utilisé par l'expérience de résilience : un message vers un
        # agent en panne est simplement perdu, comme une coupure réseau)
        self.en_panne: set[str] = set()

    # -- découverte ------------------------------------------------------
    def enregistrer(self, agent, carte: AgentCard) -> None:
        """Un agent rejoint le système et publie sa carte (découverte A2A)."""
        self.annuaire[carte.nom] = agent
        self.cartes[carte.nom] = carte

    def par_role(self, role: str) -> list[str]:
        """Decouverte par capacité : « qui joue tel rôle ? »"""
        return [nom for nom, c in self.cartes.items() if c.role == role]

    # -- remise ----------------------------------------------------------
    def send(self, msg: Message):
        self.n_messages += 1
        k = msg.performatif.name
        self.n_par_performatif[k] = self.n_par_performatif.get(k, 0) + 1
        """Remet le message ; retourne la réponse du destinataire (ou None).

        Si le destinataire est en panne, le message est journalisé mais
        PERDU (retour None) : c'est à l'expediteur de prévoir un mode
        dégradé — exactement le comportement attendu d'un SMA résilient."""
        if self.journaliser:
            self.journal.append(msg)
        if msg.destinataire in self.en_panne:
            return None
        agent = self.annuaire.get(msg.destinataire)
        if agent is None:
            return None
        return agent.recevoir(msg)

    def broadcast(self, msg: Message) -> None:
        """Diffusion a tous les agents d'un rôle donne (sujet = rôle visé)."""
        for nom in self.par_role(msg.sujet):
            self.send(Message(msg.t, msg.expediteur, nom,
                              msg.performatif, msg.sujet, msg.contenu))

    # -- statistiques (pour le chapitre résultats) -----------------------
    def stats(self) -> dict:
        """Nombre de messages par performatif — quantifie la coopération."""
        out: dict[str, int] = {}
        for m in self.journal:
            out[m.performatif.value] = out.get(m.performatif.value, 0) + 1
        out["total"] = len(self.journal)
        return out
