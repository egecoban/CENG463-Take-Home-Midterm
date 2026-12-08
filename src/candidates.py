"""The six frozen Q5 candidates (D-64): LR and categorical NB from Q2, the four tree models from Q4.

Nothing here is tuned: configurations and thresholds are read from q2_selected.json / q4_selected.json.
"""
from __future__ import annotations

import json

from src import config
from src.classifiers import make_model as make_q2_model
from src.trees import make_model as make_tree_model

CANDIDATES = ["lr", "catnb", "tree", "rf", "ada", "gb"]
SOURCE = {"lr": "q2", "catnb": "q2", "tree": "q4", "rf": "q4", "ada": "q4", "gb": "q4"}
LABEL = {"lr": "Logistic regression", "catnb": "Categorical NB (binned)", "tree": "Decision tree",
         "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting"}
SHORT = {"lr": "LR", "catnb": "CatNB", "tree": "DT", "rf": "RF", "ada": "AdaBoost", "gb": "GB"}


def frozen() -> dict:
    """{family: {"params", "threshold", "source"}} from the locked Q2 / Q4 selections."""
    q2 = json.loads((config.RESULTS / "q2_selected.json").read_text())
    q4 = json.loads((config.RESULTS / "q4_selected.json").read_text())
    out = {}
    for f in CANDIDATES:
        s = q2[f] if SOURCE[f] == "q2" else q4[f]
        out[f] = {"params": s["params"], "threshold": float(s["threshold"]), "source": SOURCE[f]}
    return out


def make_candidate(family: str, params: dict, n_jobs: int = 1):
    if SOURCE[family] == "q2":
        return make_q2_model(family, params)
    return make_tree_model(family, params, n_jobs=n_jobs)
