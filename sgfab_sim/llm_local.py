"""Superviseur LLM LOCAL : même rôle stratégique, modèle ouvert sur CPU/GPU.

POURQUOI UN SECOND MODÈLE
-------------------------
La campagne avec un modèle frontière a conclu qu'un superviseur LLM ne
déplace pas la frontière : il choisit un point qu'une constante donnerait
gratuitement. Un relecteur objectera qu'un seul modèle a été testé. Ce
module rejoue la même expérience avec un modèle ouvert de 7 milliards de
paramètres, exécuté localement, sans clé API et sans coût.

DIFFÉRENCE D'INTERFACE, À RAPPORTER
-----------------------------------
Le modèle frontière recevait deux OUTILS typés (lire le tableau de bord,
puis appliquer les paramètres), soit environ trois requêtes par cycle.
Les modèles de cette taille tiennent mal les protocoles d'appel de
fonctions en séquence ; on leur présente donc le tableau de bord dans le
message et on leur demande un objet JSON unique. C'est une requête par
cycle. Les deux campagnes testent la même QUESTION mais pas la même
interface, et la comparaison entre modèles n'est donc pas un duel : ce
sont deux tests indépendants de la même hypothèse.

Les bornes restent appliquées PAR LE CODE dans les deux cas : le modèle
propose, le garde-fou dispose.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .agentic import AgenticPolicy

_SYSTEME = """\
Tu es l'orchestrateur stratégique d'une file d'attente bancaire. \
L'ordonnanceur tactique sert selon le score \
[w_urg*urgence + w_att*(attente/cible)^1,5 + w_rsk*risque] * vitesse^gamma, \
avec une garde qui sert immédiatement tout client attendant plus de \
famine_cap minutes.

Un gamma élevé vide la file en servant d'abord les opérations courtes \
(retrait, dépôt), ce qui améliore l'attente moyenne mais fait abandonner \
les dossiers longs et rentables (crédit, ouverture de compte). Un gamma \
bas protège ces dossiers au prix de l'attente générale. Arbitre en \
regardant les abandons PAR TYPE que te donne le tableau de bord.

Bornes STRICTES : poids dans [0,05 ; 0,6], gamma dans [{G_LO} ; {G_HI}], \
famine_cap dans [60 ; 110].

Réponds UNIQUEMENT par un objet JSON, sans aucun texte autour, de la forme \
{"w_urg": nombre, "w_att": nombre, "w_rsk": nombre, "gamma": nombre, \
"famine_cap": nombre, "justification": "une phrase"}"""


class LocalStrategist:
    """Stratège LLM local. Même interface que LLMStrategist."""

    _modele = None      # partagé entre réplications : on ne recharge pas 4 Go

    def __init__(self, chemin_modele: str, llm_period_min: float = 60.0,
                 n_ctx: int = 4096, temperature: float = 0.4,
                 etiquette: str = "", verbose: bool = False,
                 gamma_bounds: tuple[float, float] = (0.8, 2.2)):
        self.chemin = chemin_modele
        self.period = llm_period_min
        self.temperature = temperature
        self.etiquette = etiquette
        self.verbose = verbose
        self.n_ctx = n_ctx
        self.g_lo, self.g_hi = gamma_bounds
        self._dernier_appel = -1e9
        self.requetes: list[dict] = []
        self.cycles: list[dict] = []

    def _charger(self):
        if LocalStrategist._modele is None:
            from llama_cpp import Llama
            LocalStrategist._modele = Llama(
                model_path=self.chemin, n_ctx=self.n_ctx,
                n_gpu_layers=-1, verbose=False)
        return LocalStrategist._modele

    def resume_telemetrie(self) -> dict:
        import numpy as np
        lat = [r["latence_s"] for r in self.requetes]
        return {
            "modele": Path(self.chemin).name,
            "n_cycles": len(self.cycles),
            "n_requetes": len(self.requetes),
            "tokens_entree": sum(r["tokens_entree"] for r in self.requetes),
            "tokens_sortie": sum(r["tokens_sortie"] for r in self.requetes),
            "cout_usd": 0.0,
            "latence_totale_s": sum(lat),
            "latence_moy_requete_s": float(np.mean(lat)) if lat else 0.0,
            "latence_p90_requete_s": float(np.percentile(lat, 90)) if len(lat) >= 5 else 0.0,
            "n_json_invalide": sum(1 for c in self.cycles if c.get("json_invalide")),
            "n_hors_bornes": sum(1 for c in self.cycles if c.get("hors_bornes")),
            "n_decisions": sum(1 for c in self.cycles if c.get("a_decide")),
        }

    def sauver(self, dossier) -> None:
        dossier = Path(dossier); dossier.mkdir(parents=True, exist_ok=True)
        for nom, lignes in (("requetes_local", self.requetes),
                            ("cycles_local", self.cycles)):
            with (dossier / f"{nom}.jsonl").open("a", encoding="utf-8") as f:
                for l in lignes:
                    f.write(json.dumps(l, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    def superviser(self, cible, kpis: dict, now: float) -> None:
        if now - self._dernier_appel < self.period:
            return
        self._dernier_appel = now
        modele = self._charger()

        avant = {"w_urg": round(cible.w["urg"], 3), "w_att": round(cible.w["att"], 3),
                 "w_rsk": round(cible.w["rsk"], 3), "gamma": round(cible.gamma, 2),
                 "famine_cap": round(cible.famine_cap, 1)}
        etat = {**kpis, "parametres_courants": avant}
        trace = {"etiquette": self.etiquette, "cycle": len(self.cycles),
                 "minute_simulee": round(now, 1), "avant": dict(avant),
                 "tableau_de_bord": etat, "a_decide": False,
                 "json_invalide": False, "hors_bornes": False}

        t0 = time.perf_counter()
        try:
            rep = modele.create_chat_completion(
                messages=[{"role": "system", "content": _SYSTEME.replace(
                               "{G_LO}", f"{self.g_lo:g}".replace(".", ",")).replace(
                               "{G_HI}", f"{self.g_hi:g}".replace(".", ","))},
                          {"role": "user",
                           "content": f"Tableau de bord à la minute {now:.0f} :\n"
                                      + json.dumps(etat, ensure_ascii=False)
                                      + "\nDonne les nouveaux paramètres."}],
                max_tokens=260, temperature=self.temperature,
                response_format={"type": "json_object"})
            txt = rep["choices"][0]["message"]["content"]
            u = rep.get("usage", {})
        except Exception as exc:
            trace["echec"] = str(exc); self.cycles.append(trace); return
        lat = time.perf_counter() - t0

        self.requetes.append({
            "etiquette": self.etiquette, "cycle": len(self.cycles),
            "minute_simulee": round(now, 1), "latence_s": round(lat, 4),
            "tokens_entree": int(u.get("prompt_tokens", 0)),
            "tokens_sortie": int(u.get("completion_tokens", 0)),
            "texte": txt[:800]})

        try:
            d = json.loads(txt)
            demande = {k: float(d[k]) for k in
                       ("w_urg", "w_att", "w_rsk", "gamma", "famine_cap")}
        except Exception:
            trace["json_invalide"] = True
            trace["latence_s"] = round(lat, 4)
            self.cycles.append(trace)
            return

        # garde-fous appliqués PAR LE CODE, comme pour le modèle frontière
        trace["hors_bornes"] = bool(
            not (self.g_lo <= demande["gamma"] <= self.g_hi)
            or not (60.0 <= demande["famine_cap"] <= 110.0)
            or any(not (0.05 <= demande[k] <= 0.60)
                   for k in ("w_urg", "w_att", "w_rsk")))
        for k, src in (("urg", "w_urg"), ("att", "w_att"), ("rsk", "w_rsk")):
            cible.w[k] = min(max(demande[src], 0.05), 0.60)
        total = sum(cible.w.values())
        for k in cible.w:
            cible.w[k] /= total
        cible.gamma = min(max(demande["gamma"], self.g_lo), self.g_hi)
        cible.famine_cap = min(max(demande["famine_cap"], 60.0), 110.0)

        trace.update(a_decide=True, demande=demande, latence_s=round(lat, 4),
                     justification=str(d.get("justification", ""))[:400],
                     apres={"w_urg": round(cible.w["urg"], 4),
                            "w_att": round(cible.w["att"], 4),
                            "w_rsk": round(cible.w["rsk"], 4),
                            "gamma": round(cible.gamma, 4),
                            "famine_cap": round(cible.famine_cap, 2)})
        self.cycles.append(trace)
        if self.verbose:
            print(f"[local t={now:.0f}] gamma={cible.gamma:.2f} "
                  f"cap={cible.famine_cap:.0f} ({lat:.1f}s)")


class AgenticLocalLLMPolicy(AgenticPolicy):
    """AgenticPolicy dont le re-réglage est supervisé par un modèle local."""

    name = "LLM-LOCAL"

    def __init__(self, chemin_modele: str, llm_period_min: float = 60.0,
                 etiquette: str = "", verbose: bool = False,
                 gamma_bounds: tuple[float, float] = (0.8, 2.2), **kw):
        kw.setdefault("gamma_bounds", gamma_bounds)
        super().__init__(**kw)
        self.strategist = LocalStrategist(chemin_modele, llm_period_min,
                                          etiquette=etiquette, verbose=verbose,
                                          gamma_bounds=gamma_bounds)

    # mêmes compteurs par type que la politique LLM distante
    def on_day_start(self, config, ctx) -> None:
        super().on_day_start(config, ctx)
        self._arr_type: dict[str, int] = {}
        self._ab_type: dict[str, int] = {}

    def _nom(self, rec):
        t = rec.client.service_type
        return t if isinstance(t, str) else t.name

    def on_arrival(self, rec, now, ctx) -> None:
        super().on_arrival(rec, now, ctx)
        t = self._nom(rec); self._arr_type[t] = self._arr_type.get(t, 0) + 1

    def on_abandon(self, rec, now, ctx) -> None:
        super().on_abandon(rec, now, ctx)
        t = self._nom(rec); self._ab_type[t] = self._ab_type.get(t, 0) + 1

    def on_periodic(self, now, ctx) -> None:
        super().on_periodic(now, ctx)
        import numpy as np
        from .entities import ClientClass, WAIT_TARGET_MIN
        waits = np.array([w for w, _, servi in self.recent_waits if servi])
        ab = {t: round(self._ab_type.get(t, 0) / n, 3)
              for t, n in sorted(self._arr_type.items()) if n >= 5}
        n_long = sum(self._arr_type.get(t, 0) for t in ("ouverture_compte", "credit"))
        ab_long = (sum(self._ab_type.get(t, 0) for t in ("ouverture_compte", "credit"))
                   / n_long if n_long else 0.0)
        prio = [(w, c) for w, c, s in self.recent_waits
                if s and c is not ClientClass.NORMAL]
        sla = (sum(1 for w, c in prio if w <= WAIT_TARGET_MIN[c]) / len(prio)
               if prio else None)
        kpis = {
            "minute_de_la_journee": round(now, 1),
            "charge_estimee_rho": round(self._rho_estime(), 2),
            "attente_mediane_min": round(float(np.median(waits)), 1) if len(waits) else 0,
            "attente_p90_min": round(float(np.percentile(waits, 90)), 1) if len(waits) >= 5 else 0,
            "longueur_file": len(getattr(ctx, "queue", []) or []),
            "abandons_par_type": ab,
            "abandon_dossiers_longs": round(ab_long, 3),
            "part_cibles_prioritaires_tenues": round(sla, 3) if sla is not None else None,
        }
        self.strategist.superviser(self, kpis, now)
