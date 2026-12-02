"""Safe inference for the reviewed, original Phase 4 gradient-boosting trees."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .features import NAMES
from .quantile_metrics import correct_quantiles

PORTABLE_SHA256="aa4756b15019f0eaa8c10912044d8164b6c67ece676367ff67abe0aab04b77a6"


def load(root):
    root = Path(root)
    path = root / "results/quantile_regression/boost_03_portable.json"
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=PORTABLE_SHA256:raise ValueError("portable model checksum mismatch")
    doc = json.loads(path.read_text())
    manifest = json.loads((root / "results/quantile_regression/final_quantile_model_manifest.json").read_text())
    if doc["feature_order"] != NAMES or doc["feature_order"] != manifest["feature_order"]:
        raise ValueError("feature order mismatch")
    if doc["levels"] != manifest["levels"] or doc["source_config_sha256"] != manifest["config_sha256"]:
        raise ValueError("model metadata mismatch")
    for level, info in manifest["frozen"]["boost"]["models"].items():
        if doc["source_model_sha256"].get(level) != info["sha256"]:
            raise ValueError("source model digest mismatch")
    if len(doc["models"]) != 3 or any(len(spec["trees"]) != 200 for spec in doc["models"].values()):
        raise ValueError("model count mismatch")
    return doc,digest


def predict(doc, x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(NAMES) or not np.isfinite(x).all():
        raise ValueError("expected finite features in frozen order")
    columns = []
    for tau in doc["levels"]:
        spec = doc["models"][str(tau)]
        scaled = (x - np.asarray(spec["mean"])) / np.asarray(spec["scale"])
        values = np.full(x.shape[0], spec["initial"])
        for tree in spec["trees"]:
            node = np.zeros(x.shape[0], dtype=int)
            left = np.asarray(tree["left"])
            while True:
                active = left[node] != -1
                if not active.any():
                    break
                rows = np.flatnonzero(active)
                current = node[rows]
                feature = np.asarray(tree["feature"])[current]
                threshold = np.asarray(tree["threshold"])[current]
                go_left = scaled[rows, feature] <= threshold
                node[rows] = np.where(go_left, np.asarray(tree["left"])[current],
                                      np.asarray(tree["right"])[current])
            values += spec["learning_rate"] * np.asarray(tree["value"])[node]
        columns.append(values)
    raw = np.column_stack(columns)
    return raw, correct_quantiles(raw, doc["levels"])
