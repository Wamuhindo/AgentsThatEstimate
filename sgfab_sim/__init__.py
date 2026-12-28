"""SIGFAB-Sim : simulateur de files d'attente bancaires (Equity BCDC, Goma).

Simulateur à événements discrets (DES) pour comparer des politiques de
gestion de file d'attente :

- PAPS / FCFS (premier arrive, premier servi)
- Priorité statique non préemptive (PRIO-NP)
- Priorité statique préemptive (PRIO-P)
- SJF / SPT (plus court temps de service espéré d'abord)
- AGENTIC : agent orchestrateur adaptatif (percevoir - raisonner - agir - apprendre)

Le simulateur rejoue une même trace de clients (arrivées, classes, durées de
service, patiences) sous chaque politique (nombres aléatoires communs), ce qui
permet des comparaisons appariées statistiquement robustes.
"""

__version__ = "1.0.0"
