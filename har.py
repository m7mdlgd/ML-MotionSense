"""
Helpers for the CIE 317 HAR project. MotionSense and your converted recordings are RAW signals:
12 columns at 50 Hz, no ready-made features. Windows and features are yours to design.

    recs = load_recordings("MotionSense", "ms")      # or load_recordings("converted", "local")
    W, y, groups, meta = make_windows(recs)          # W: (n, 128, 12); groups = participant IDs
    X = FEATURE_SETS["baseline_v1"](W)               # simple baseline, 52 features

Run a saved model from a fresh terminal:
    python har.py artifacts/phase1_model.joblib converted results/predictions.csv [--proba]
"""
import hashlib
import inspect
import os
import pickle
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from threadpoolctl import threadpool_limits

# Activity labels and display names.
ACTIVITIES = {"wlk": "walking", "jog": "jogging", "ups": "walking upstairs",
              "dws": "walking downstairs", "sit": "sitting", "std": "standing"}
SEATED_START = {"sit"}          # activities that start seated (the converter skips its standing check)

FS, WIN, STEP = 50, 128, 64     # 50 Hz, 2.56 s windows, 50% overlap
COLUMNS = ["attitude.roll", "attitude.pitch", "attitude.yaw", "gravity.x", "gravity.y", "gravity.z",
           "rotationRate.x", "rotationRate.y", "rotationRate.z",
           "userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]


def load_recordings(root, source):
    """Read every <label>_<session>/sub_<participant>.csv under root. source tags the participant IDs ('ms', 'local')."""
    recs = []
    for f in sorted(Path(root).rglob("sub_*.csv")):
        label, _, session = f.parent.name.partition("_")
        if label not in ACTIVITIES or "__MACOSX" in f.parts:
            continue
        df = pd.read_csv(f, index_col=0)
        if not set(COLUMNS) <= set(df.columns):
            raise ValueError(f"{f}: not in MotionSense format. Convert phone recordings with convert_sensorlogger.py")
        person = f.stem[4:]
        recs.append({"activity": label, "participant": f"{source}:{person}",
                     "recording_id": f"{source}:{label}_{person}_{session}",
                     "data": df[COLUMNS].to_numpy(np.float32)})
    if not recs:
        raise FileNotFoundError(f"no <label>_<session>/sub_<participant>.csv files under {root}")
    return recs


def make_windows(recs, win=WIN, step=STEP):
    """Cut each recording into windows (never across two recordings). Returns W, y, groups, meta."""
    Ws, rows = [], []
    for r in recs:
        starts = np.arange(0, len(r["data"]) - win + 1, step)
        if len(starts):
            Ws.append(r["data"][starts[:, None] + np.arange(win)])
            rows += [{"recording_id": r["recording_id"], "participant": r["participant"],
                      "activity": r["activity"], "start_s": s / FS} for s in starts]
    meta = pd.DataFrame(rows)
    return np.concatenate(Ws), meta.activity.to_numpy(), meta.participant.to_numpy(), meta


def extract_features(W):
    """Baseline: mean, std, min and max of 11 signals plus the size of user acceleration and rotation (52 features).
    Yaw is left out: it is the compass heading, not the movement. A starting point only; design better ones."""
    W = np.asarray(W, dtype=np.float32)
    keep = [i for i in range(12) if i != 2]
    C = np.concatenate([W[:, :, keep],
                        np.linalg.norm(W[:, :, 9:12], axis=2, keepdims=True),
                        np.linalg.norm(W[:, :, 6:9], axis=2, keepdims=True)], axis=2)
    return np.concatenate([C.mean(1), C.std(1), C.min(1), C.max(1)], axis=1)


def gravity_features_v1(W):
    """192 features built around gravity, so most of them do not depend on how the phone is turned in the pocket.
    All helpers are inside this function on purpose: the saved-model check then covers every line of it."""
    W = np.asarray(W, dtype=np.float32)
    eps = 1e-6

    # 1) SIGNALS: gravity tells us where "down" is, so split movement into vertical and horizontal parts
    grav, gyro, acc = W[:, :, 3:6], W[:, :, 6:9], W[:, :, 9:12]
    down = grav / np.linalg.norm(grav, axis=2, keepdims=True)
    acc_v = (acc * down).sum(2)                                             # vertical acceleration
    acc_h = np.linalg.norm(acc - acc_v[..., None] * down, axis=2)           # horizontal acceleration (size)
    gyro_v = (gyro * down).sum(2)                                           # turning left/right
    gyro_h = np.linalg.norm(gyro - gyro_v[..., None] * down, axis=2)        # leg swing (size)
    jerk = np.linalg.norm(np.diff(acc, axis=1, prepend=acc[:, :1]) * FS, axis=2)   # how suddenly acceleration changes
    S = np.stack([acc_v, acc_h, np.linalg.norm(acc, axis=2), gyro_v, gyro_h, np.linalg.norm(gyro, axis=2), jerk,
                  grav[:, :, 1], np.linalg.norm(grav[:, :, [0, 2]], axis=2)], axis=2)    # last two: thigh angle

    # 2) STATISTICS of each signal (9 signals x 11 = 99)
    mean, std = S.mean(1), S.std(1) + eps
    z = (S - mean[:, None]) / std[:, None]
    feats = [mean, std, S.min(1), S.max(1), *np.percentile(S, [10, 25, 50, 75, 90], axis=1), (z ** 3).mean(1), (z ** 4).mean(1)]

    # 3) RHYTHM: which frequencies are strong and how regular the steps are (8 signals x 11 = 88)
    n = W.shape[1]
    X = S[:, :, :8] - S[:, :, :8].mean(1, keepdims=True)
    power = np.abs(np.fft.rfft(X * np.hanning(n)[None, :, None], axis=1)) ** 2
    freq = np.fft.rfftfreq(n, 1 / FS)
    total = power.sum(1) + eps
    share = power / total[:, None]
    for lo, hi in [(0.3, 1.2), (1.2, 2.2), (2.2, 3.5), (3.5, 6), (6, 10), (10, 25)]:
        feats.append(share[:, (freq >= lo) & (freq < hi)].sum(1))           # share of energy in each band
    feats += [freq[power[:, 1:].argmax(1) + 1], -(share * np.log(share + 1e-9)).sum(1), np.log(total)]
    auto = np.fft.irfft(np.abs(np.fft.rfft(X, 2 * n, axis=1)) ** 2, axis=1)
    auto = auto / (auto[:, :1] + eps)
    lag = slice(12, 75)                                                     # 0.24 to 1.5 seconds
    feats += [auto[:, lag].max(1), (auto[:, lag].argmax(1) + 12) / FS]      # step regularity and step time

    # 4) TIMING between signals, useful for up vs down stairs (5)
    def corr(a, b):
        a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        return ((a * b).mean(1) / (a.std(1) * b.std(1) + eps))[:, None]
    gy = grav[:, :, 1]
    feats += [corr(acc_v, acc_h), corr(acc_v, gyro_h), corr(acc_v, gy), corr(acc_h, gyro_h), corr(gyro_h, gy)]
    return np.nan_to_num(np.concatenate(feats, axis=1))


# Feature functions by versioned name. Saved models store this name and a fingerprint of the function's code,
# so a model cannot silently receive different features. Never edit a function after saving a model with it:
# add your new version under a new name (e.g. "my_features_v2"). Keep your functions in this file.
FEATURE_SETS = {"baseline_v1": extract_features, "gravity_v1": gravity_features_v1}


def feature_fingerprint(name):
    fn = FEATURE_SETS[name]
    try:
        code = inspect.getsource(fn)
    except (OSError, TypeError):
        code = fn.__code__.co_code.hex()
    return hashlib.sha1(code.encode()).hexdigest()[:10]


class XGBoost(ClassifierMixin, BaseEstimator):
    """XGBoost that accepts activity names as labels and gives every activity equal weight (like class_weight="balanced")."""
    def __init__(self, n_estimators=200, learning_rate=0.1, max_depth=6, random_state=0, n_jobs=1):
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth
        self.random_state, self.n_jobs = random_state, n_jobs

    def fit(self, X, y):
        from xgboost import XGBClassifier                  # only needed for this model
        self.classes_, k = np.unique(np.asarray(y, dtype=str), return_inverse=True)
        weight = len(k) / (len(self.classes_) * np.bincount(k))
        self.model_ = XGBClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth,
                                    tree_method="hist", random_state=self.random_state, n_jobs=self.n_jobs).fit(X, k, sample_weight=weight[k])
        return self

    def __getstate__(self):                                # save trees in XGBoost's portable format: the default one
        state = dict(self.__dict__)                        # does not open on Windows when it was saved on Linux
        if "model_" in state:
            state["model_"] = bytes(self.model_.get_booster().save_raw("ubj"))
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if isinstance(state.get("model_"), bytes):
            from xgboost import XGBClassifier
            self.model_ = XGBClassifier(n_jobs=self.n_jobs)
            self.model_.load_model(bytearray(state["model_"]))

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def save_model(path, pipeline, feature_set, notes=""):
    """Save a fitted pipeline with its feature-set name and fingerprint. An existing file is never overwritten."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists. Saved models are never overwritten: use a new file name.")
    bundle = {"pipeline": pipeline, "feature_set": feature_set, "feature_fingerprint": feature_fingerprint(feature_set),
              "classes": [str(c) for c in pipeline.classes_],
              "notes": notes, "model_id": f"{path.stem}-{hashlib.sha1(pickle.dumps(pipeline)).hexdigest()[:8]}"}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return bundle


def load_model(path):
    return joblib.load(path)


def predict(model, W, proba=False):
    """Features + prediction for windows W. proba=True gives class probabilities (columns = model['classes'])."""
    name = model["feature_set"]
    if name not in FEATURE_SETS or feature_fingerprint(name) != model["feature_fingerprint"]:
        raise RuntimeError(f"feature set '{name}' is missing or has changed since this model was saved. "
                           "Restore the original function in har.py; put new features under a new name.")
    X = FEATURE_SETS[name](W)
    return model["pipeline"].predict_proba(X) if proba else model["pipeline"].predict(X)


def export_predictions(path, meta, pred, model, proba=None):
    """The prediction file used for scoring: one row per window, plus p_<label> columns if proba is given."""
    out = pd.DataFrame({"sample_id": range(len(meta)), "recording_id": meta.recording_id, "participant": meta.participant,
                        "window_start_s": meta.start_s, "predicted": pred, "true_label": meta.activity,
                        "model_id": model["model_id"]})
    for k, c in enumerate(model["classes"] if proba is not None else []):
        out[f"p_{c}"] = np.round(proba[:, k], 4)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def measure(path, W, repeats=200, warmup=20):
    """Model measurements: saved file size and median time to classify one window (features + prediction, one CPU thread)."""
    model = load_model(path)
    times = []
    with threadpool_limits(limits=1):
        for k in range(warmup + repeats):
            t0 = time.perf_counter()
            predict(model, W[k % len(W)][None])
            times.append(time.perf_counter() - t0)
    return {"model_id": model["model_id"], "size_KB": round(os.path.getsize(path) / 1024, 1),
            "ms_per_window": round(float(np.median(times[warmup:])) * 1000, 3),
            "machine": f"{platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()}"}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Predict converted recordings with a saved model.")
    ap.add_argument("model"); ap.add_argument("data_dir"); ap.add_argument("out_csv")
    ap.add_argument("--proba", action="store_true", help="add one probability column per class")
    a = ap.parse_args()
    model = load_model(a.model)
    recs = load_recordings(a.data_dir, "local")
    if "harmonise.from_50hz" in model.get("notes", ""):     # Phase 2 models were trained on harmonised signals
        from harmonise import from_50hz
        for r in recs:
            r["data"] = from_50hz(r["data"])
        print("recordings processed with harmonise.from_50hz (this model needs it)")
    W, y, groups, meta = make_windows(recs)
    export_predictions(a.out_csv, meta, predict(model, W), model, predict(model, W, proba=True) if a.proba else None)
    print(f"{len(W)} windows -> {a.out_csv} (model {model['model_id']})")
