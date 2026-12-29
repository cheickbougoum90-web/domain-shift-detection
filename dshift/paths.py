"""Emplacements des sorties d'un scénario."""
from __future__ import annotations

import json
from pathlib import Path

from .config import OUT


def prepared_dir(scenario: str) -> Path:
    return OUT / "prepared" / scenario


def finetuned_dir(scenario: str) -> Path:
    return OUT / "finetuned" / scenario


def results_dir(scenario: str) -> Path:
    return OUT / "results" / scenario


def pred_path(scenario: str, model_id: str, split: str) -> Path:
    return results_dir(scenario) / "predictions" / model_id / f"{split}.json"


def finetuned_models(scenario: str) -> dict[str, dict]:
    """{identifiant: méta-données} des modèles affinés disponibles pour ce scénario."""
    from .scenarios import SCENARIOS

    out = {}
    dirs = [finetuned_dir(scenario)]
    if SCENARIOS.get(scenario, {}).get("weights_from"):  # modèles entraînés dans un autre scénario (même source)
        dirs.append(finetuned_dir(SCENARIOS[scenario]["weights_from"]))
    for d in dirs:
        for meta in sorted(d.glob("*.json")) if d.exists() else []:
            info = json.loads(meta.read_text(encoding="utf-8"))
            if meta.stem not in out and (d / Path(info["weights"]).name).exists():
                info["weights"] = str(d / Path(info["weights"]).name)
                out[meta.stem] = info
    return out
