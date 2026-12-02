"""Phase 5 base-interval interface; loading only trusted local model artifacts."""
import hashlib,json
from pathlib import Path
from .features import features,origin,NAMES
from .quantile_models import predict_interval


def load_frozen_models(project_root,family,manifest_path='results/quantile_regression/final_quantile_model_manifest.json'):
    import joblib
    root=Path(project_root);manifest=json.loads((root/manifest_path).read_text())
    if manifest['feature_order']!=NAMES:raise ValueError('feature schema differs')
    spec=manifest['frozen'][family];models={}
    for tau,info in spec['models'].items():
        path=(root/info['local_path']).resolve()
        if not path.is_relative_to(root.resolve()):raise ValueError('model path escapes project')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=info['sha256']:raise ValueError('model checksum mismatch')
        # joblib uses pickle: load only files created and trusted in this local run.
        models[float(tau)]=joblib.load(path)
    return manifest,models


def predict_at(t,history,manifest,models,family):
    """History must contain only actually released observations; no outcome is used to fit."""
    vector,status=features(t,history)
    record=dict(target_key=str(t),target_timestamp=str(t),forecast_origin=str(origin(t)),model_id=manifest['frozen'][family]['candidate'],config_hash=manifest['config_sha256'],eligibility_status=status,reason='' if status=='ok' else status,postprocessing_version='sort_then_nonnegative_v1')
    if vector is None:
        return dict(record,raw_q05=None,raw_q50=None,raw_q95=None,q05=None,q50=None,q95=None,lower=None,median=None,upper=None)
    out=predict_interval(models,[vector],manifest['levels']);r=out['raw'][0];q=out['quantiles'][0]
    return dict(record,raw_q05=float(r[0]),raw_q50=float(r[1]),raw_q95=float(r[2]),q05=float(q[0]),q50=float(q[1]),q95=float(q[2]),lower=float(q[0]),median=float(q[1]),upper=float(q[2]))
