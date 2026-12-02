"""One-time, reviewed export of the user's verified Phase 4 sklearn artifacts.

Run only on locally trusted joblib files. The resulting JSON has no executable
serialization and is the portable inference artifact used by later phases.
"""
import hashlib
import json
from pathlib import Path
from .predict_quantile_interval import load_frozen_models


def export(root):
    root = Path(root)
    manifest, models = load_frozen_models(root, "boost")
    result = {"source_config_sha256": manifest["config_sha256"],
              "source_model_sha256": {k: v["sha256"] for k, v in manifest["frozen"]["boost"]["models"].items()},
              "feature_order": manifest["feature_order"], "levels": manifest["levels"], "models": {}}
    for tau, model in models.items():
        scaler, gb = model.steps[0][1], model.steps[1][1]
        if gb.loss != "quantile" or gb.n_estimators_ != 200 or gb.learning_rate != .05:
            raise ValueError("unexpected selected model")
        if len(gb.estimators_) != 200 or gb.n_features_in_ != len(manifest["feature_order"]):
            raise ValueError("model shape differs from frozen manifest")
        trees = []
        for (estimator,) in gb.estimators_:
            tree = estimator.tree_
            trees.append({"left": tree.children_left.tolist(), "right": tree.children_right.tolist(),
                          "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
                          "value": tree.value[:, 0, 0].tolist()})
        result["models"][str(tau)] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                                       "initial": float(gb.init_.constant_[0, 0]),
                                       "learning_rate": gb.learning_rate, "trees": trees}
    target = root / "results/quantile_regression/boost_03_portable.json"
    target.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"{target}: {digest}")
    return target


if __name__ == "__main__":
    export(Path.cwd())
