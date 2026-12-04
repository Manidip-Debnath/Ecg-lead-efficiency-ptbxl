"""ecglib: core functions for the lead-efficient ECG study (PTB-XL).

Everything that the notebook (and the test suite) needs lives here so that it
can be unit tested, coverage-measured and reused outside the notebook.
"""
import ast
import time
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks, welch
from scipy.stats import skew, kurtosis
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, f1_score, log_loss)

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_SETS = {12: LEADS, 6: LEADS[:6], 3: ["I", "II", "V2"], 2: ["I", "II"], 1: ["II"]}
FS = 100          # sampling rate (Hz) of the 100 Hz PTB-XL version
N_SAMPLES = 1000  # 10 s at 100 Hz
PER_LEAD_FEATURES = ["mean", "std", "skew", "kurt", "min", "max",
                     "r_amp", "s_amp", "st_level", "t_amp", "qrs_area",
                     "bp_low", "bp_mid", "bp_high", "spec_entropy"]
GLOBAL_FEATURES = ["hr", "sdnn", "rmssd", "rr_range", "n_beats", "qrs_width"]


def set_seed(seed):
    """Seed python, numpy and (if installed) torch."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------
def parse_scp_codes(value):
    """scp_codes is stored as a text dictionary in PTB-XL; return a dict."""
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, dict):
        raise ValueError("scp_codes must be a dict, got %r" % type(parsed))
    return parsed


def code_to_superclass_map(scp_statements):
    """Map each diagnostic SCP statement to its diagnostic superclass."""
    scp = scp_statements[scp_statements["diagnostic"] == 1]
    scp = scp[scp["diagnostic_class"].notna()]
    return {code: cls for code, cls in scp["diagnostic_class"].items() if cls in SUPERCLASSES}


def build_labels(db, scp_statements):
    """Return (db_kept, Y). Y has one column per superclass, rows without any
    diagnostic superclass are dropped."""
    cmap = code_to_superclass_map(scp_statements)
    codes = db["scp_codes"].apply(parse_scp_codes)
    rows = []
    for d in codes:
        present = {cmap[c] for c in d if c in cmap}
        rows.append([int(c in present) for c in SUPERCLASSES])
    Y = np.asarray(rows, dtype=np.float32).reshape(len(db), len(SUPERCLASSES))
    keep = Y.sum(axis=1) > 0
    out = db.loc[keep].copy()
    out["scp_dict"] = codes[keep].values
    return out, Y[keep]


# ----------------------------------------------------------------------------
# Signal preprocessing
# ----------------------------------------------------------------------------
def bandpass(X, fs=FS, lo=0.5, hi=40.0, order=4):
    """Zero-phase Butterworth band-pass along the time axis (axis=1)."""
    if not (0 < lo < hi < fs / 2):
        raise ValueError("need 0 < lo < hi < fs/2")
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, X, axis=1).astype(np.float32)


def fit_zscore(X_train):
    """Per-lead mean/std from the TRAINING data only."""
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1))
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_zscore(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


def lead_indices(leads):
    """leads: int (12/6/3/2/1) or list of lead names -> list of column indices."""
    names = LEAD_SETS[leads] if isinstance(leads, (int, np.integer)) else list(leads)
    if len(set(names)) != len(names):
        raise ValueError("duplicate leads")
    return [LEADS.index(n) for n in names]


def select_leads(X, leads):
    return X[:, :, lead_indices(leads)]


# ----------------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------------
def detect_rpeaks(sig, fs=FS):
    """Light Pan-Tompkins style detector. sig: 1-D filtered signal."""
    sig = np.asarray(sig, dtype=np.float64)
    if sig.size < fs or np.ptp(sig) < 1e-9:
        return np.array([], dtype=int)
    d = np.diff(sig, prepend=sig[0])
    energy = d ** 2
    win = max(int(0.12 * fs), 1)
    integ = np.convolve(energy, np.ones(win) / win, mode="same")
    thr = 0.3 * np.percentile(integ, 99)
    cand, _ = find_peaks(integ, height=thr, distance=int(0.25 * fs))
    peaks = []
    half = int(0.06 * fs)
    for c in cand:
        lo, hi = max(c - half, 0), min(c + half + 1, sig.size)
        peaks.append(lo + int(np.argmax(np.abs(sig[lo:hi]))))
    return np.unique(np.asarray(peaks, dtype=int))


def beat_template(sig, peaks, pre=20, post=40):
    """Average beat around R peaks; returns (template, n_beats_used)."""
    ok = [p for p in peaks if p - pre >= 0 and p + post < len(sig)]
    if not ok:
        return np.zeros(pre + post, dtype=np.float64), 0
    beats = np.stack([sig[p - pre:p + post] for p in ok])
    return beats.mean(axis=0), len(ok)


def _template_features(tmpl, pre=20):
    base = np.mean(tmpl[:8])                      # PR/baseline segment
    r_amp = tmpl[pre] - base
    s_amp = np.min(tmpl[pre:pre + 10]) - base
    st = np.mean(tmpl[pre + 8:pre + 14]) - base   # ~80-140 ms after R
    seg = tmpl[pre + 18:pre + 38] - base
    t_amp = seg[np.argmax(np.abs(seg))]
    qrs_area = np.sum(np.abs(tmpl[pre - 5:pre + 8] - base))
    return r_amp, s_amp, st, t_amp, qrs_area


def _qrs_width(tmpl, pre=20, fs=FS):
    a = np.abs(tmpl - np.mean(tmpl[:8]))
    if a[pre] < 1e-9:
        return np.nan
    above = np.flatnonzero(a[max(pre - 10, 0):pre + 15] >= 0.25 * a[pre])
    return (above[-1] - above[0] + 1) * 1000.0 / fs


def feature_names(leads=LEADS):
    names = ["%s__%s" % (l, f) for l in leads for f in PER_LEAD_FEATURES]
    return names + ["global__%s" % g for g in GLOBAL_FEATURES]


def extract_features_record(x, fs=FS, rpeak_lead="II"):
    """x: (T, 12) filtered signal -> 1-D feature vector (len = feature_names())."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 12:
        raise ValueError("expected (T, 12)")
    ref = x[:, LEADS.index(rpeak_lead)]
    peaks = detect_rpeaks(ref, fs)
    f, pxx = welch(x, fs=fs, nperseg=min(256, x.shape[0]), axis=0)
    total = pxx.sum(axis=0) + 1e-12
    band = lambda lo, hi: pxx[(f >= lo) & (f < hi)].sum(axis=0) / total
    p = pxx / total
    spec_entropy = -(p * np.log(p + 1e-12)).sum(axis=0) / np.log(len(f))
    st_mean, st_std = x.mean(axis=0), x.std(axis=0)
    st_skew = np.nan_to_num(skew(x, axis=0))
    st_kurt = np.nan_to_num(kurtosis(x, axis=0))
    bl, bm, bh = band(0.5, 5), band(5, 15), band(15, 40)
    feats = []
    for j in range(12):
        tmpl, _ = beat_template(x[:, j], peaks)
        r, s, st, t, qa = _template_features(tmpl)
        feats.extend([st_mean[j], st_std[j], st_skew[j], st_kurt[j], x[:, j].min(), x[:, j].max(),
                      r, s, st, t, qa, bl[j], bm[j], bh[j], spec_entropy[j]])
    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs
        hr = 60.0 / rr.mean()
        sdnn = rr.std() * 1000
        rmssd = np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000 if len(rr) > 1 else np.nan
        rng_rr = (rr.max() - rr.min()) * 1000
    else:
        hr = sdnn = rmssd = rng_rr = np.nan
    tmpl2, nb = beat_template(ref, peaks)
    feats.extend([hr, sdnn, rmssd, rng_rr, float(len(peaks)), _qrs_width(tmpl2) if nb else np.nan])
    return np.asarray(feats, dtype=np.float64)


def extract_features(X, fs=FS, n_jobs=1, batch=64):
    """X: (N, T, 12) -> DataFrame (N, F)."""
    from joblib import Parallel, delayed

    def run(chunk):
        return np.stack([extract_features_record(r, fs) for r in chunk])
    chunks = [X[i:i + batch] for i in range(0, len(X), batch)]
    parts = Parallel(n_jobs=n_jobs)(delayed(run)(c) for c in chunks)
    return pd.DataFrame(np.vstack(parts), columns=feature_names())


def columns_for_leads(columns, leads):
    """Feature columns that are computable from the given lead set."""
    names = set(LEAD_SETS[leads] if isinstance(leads, (int, np.integer)) else leads)
    return [c for c in columns if c.startswith("global__") or c.split("__")[0] in names]


# ----------------------------------------------------------------------------
# Feature selection helpers (all fitted on TRAINING data only)
# ----------------------------------------------------------------------------
def drop_low_variance(df, thresh=1e-10):
    keep = [c for c in df.columns if np.nanvar(df[c].values) > thresh]
    return keep, [c for c in df.columns if c not in keep]


def _rank_corr(df):
    ranks = df.rank(method="average").values
    ranks = ranks - ranks.mean(axis=0)
    norm = np.linalg.norm(ranks, axis=0)
    norm[norm == 0] = 1.0
    z = ranks / norm
    return z.T @ z


def drop_correlated(df, relevance, thresh=0.95):
    """Greedy redundancy filter: visit features by decreasing relevance and
    keep one only if |Spearman| with every kept feature <= thresh."""
    cols = list(df.columns)
    corr = np.abs(_rank_corr(df))
    order = np.argsort(-np.asarray([relevance[c] for c in cols]))
    kept, dropped = [], {}
    for i in order:
        partner = None
        for k in kept:
            if corr[i, k] > thresh:
                partner = k
                break
        if partner is None:
            kept.append(i)
        else:
            dropped[cols[i]] = (cols[partner], float(corr[i, partner]))
    return [cols[i] for i in sorted(kept)], dropped


def vif_values(df, ridge=1e-6):
    """Variance inflation factors from the inverse correlation matrix."""
    z = (df.values - df.values.mean(axis=0)) / (df.values.std(axis=0) + 1e-12)
    corr = np.corrcoef(z, rowvar=False)
    corr = np.atleast_2d(corr) + ridge * np.eye(z.shape[1])
    return pd.Series(np.diag(np.linalg.inv(corr)), index=df.columns)


def vif_prune(df, thresh=10.0, relevance=None, max_iter=500):
    """Iteratively drop the feature with the largest VIF (least relevant on ties)."""
    cols = list(df.columns)
    removed = []
    for _ in range(max_iter):
        if len(cols) < 2:
            break
        v = vif_values(df[cols])
        if v.max() <= thresh:
            break
        worst = v.idxmax()
        cols.remove(worst)
        removed.append((worst, float(v.max())))
    return cols, removed


def choose_k_one_se(ks, means, ses):
    """Smallest k whose mean score is within one standard error of the best."""
    ks, means, ses = np.asarray(ks), np.asarray(means, float), np.asarray(ses, float)
    best = int(np.argmax(means))
    limit = means[best] - ses[best]
    ok = np.flatnonzero(means >= limit)
    return int(ks[ok[np.argmin(ks[ok])]])


def impute_median(F, medians=None):
    """Median imputation; medians must come from TRAINING rows."""
    med = F.median() if medians is None else medians
    return F.fillna(med).fillna(0.0), med


def feature_relevance(F, Y, max_rows=4000, seed=0):
    """Mutual information of each feature with each class (max-normalised per class), averaged."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(F)) if len(F) <= max_rows else rng.choice(len(F), max_rows, replace=False)
    values = F.iloc[idx].values
    score = np.zeros(F.shape[1])
    for k in range(Y.shape[1]):
        mi = mutual_info_classif(values, Y[idx, k], random_state=seed)
        score += mi / (mi.max() + 1e-12)
    return pd.Series(score / Y.shape[1], index=F.columns)


def select_features(Ftr, Ytr, corr_thresh=0.95, vif_thresh=10.0, max_features=40, seed=0):
    """Full selection chain on TRAINING data: variance -> relevance -> redundancy -> VIF -> top-k."""
    keep_var, _ = drop_low_variance(Ftr)
    rel = feature_relevance(Ftr[keep_var], Ytr, seed=seed)
    keep_corr, dropped = drop_correlated(Ftr[keep_var], rel, corr_thresh)
    keep_vif, removed = vif_prune(Ftr[keep_corr], vif_thresh)
    final = list(rel[keep_vif].sort_values(ascending=False).index[:max_features])
    return {"final": final, "relevance": rel, "after_variance": keep_var, "after_corr": keep_corr,
            "after_vif": keep_vif, "dropped_corr": dropped, "removed_vif": removed}


def run_mini_pipeline(F, Y, folds, leads=12, seed=0, corr_thresh=0.95, vif_thresh=10.0,
                      max_features=40, C=0.5):
    """Feature table -> selection -> logistic regression -> metrics.
    F: DataFrame of 12-lead features; folds: strat_fold per row. Uses folds 1-8 / 9 / 10."""
    set_seed(seed)
    folds = np.asarray(folds)
    tr, va, te = folds <= 8, folds == 9, folds == 10
    cols = columns_for_leads(list(F.columns), leads)
    Ftr, med = impute_median(F.loc[tr, cols])
    sel = select_features(Ftr, Y[tr], corr_thresh, vif_thresh, max_features, seed)
    final = sel["final"]
    mean, std = Ftr[final].values.mean(axis=0), Ftr[final].values.std(axis=0) + 1e-12

    def z(rows):
        Fm, _ = impute_median(F.loc[rows, cols], med)
        return (Fm[final].values - mean) / std
    clf = OneVsRestClassifier(LogisticRegression(C=C, class_weight="balanced", max_iter=1000))
    clf.fit(z(tr), Y[tr])
    p_va, p_te = clf.predict_proba(z(va)), clf.predict_proba(z(te))
    thr = best_thresholds(Y[va], p_va)
    return {"columns": final, "medians": med, "mean": mean, "std": std, "thr": thr, "selection": sel,
            "p_val": p_va, "p_test": p_te, "val_auroc": macro_auc(Y[va], p_va),
            "test_auroc": macro_auc(Y[te], p_te)}


# ----------------------------------------------------------------------------
# Metrics and statistics
# ----------------------------------------------------------------------------
def per_class_auc(y, p):
    return np.array([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])])


def macro_auc(y, p):
    return float(per_class_auc(y, p).mean())


def macro_ap(y, p):
    return float(np.mean([average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))


def best_thresholds(y, p, grid=None):
    """Per-class threshold maximizing F1 (call on the VALIDATION fold only)."""
    grid = np.linspace(0.02, 0.98, 49) if grid is None else grid
    thr = []
    for k in range(y.shape[1]):
        scores = [f1_score(y[:, k], p[:, k] >= t, zero_division=0) for t in grid]
        thr.append(grid[int(np.argmax(scores))])
    return np.asarray(thr)


def multilabel_metrics(y, p, thr):
    """Accuracy-type and error-type metrics at the given thresholds."""
    pred = (p >= thr).astype(int)
    y = y.astype(int)
    tp = ((pred == 1) & (y == 1)).sum(axis=0)
    tn = ((pred == 0) & (y == 0)).sum(axis=0)
    fp = ((pred == 1) & (y == 0)).sum(axis=0)
    fn = ((pred == 0) & (y == 1)).sum(axis=0)
    eps = 1e-12
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "macro_auroc": macro_auc(y, p),
        "macro_auprc": macro_ap(y, p),
        "macro_f1": float(np.mean([f1_score(y[:, k], pred[:, k], zero_division=0) for k in range(y.shape[1])])),
        "label_accuracy": float((tp + tn).sum() / y.size),
        "subset_accuracy": float((pred == y).all(axis=1).mean()),
        "hamming_loss": float((pred != y).mean()),
        "sensitivity": float(np.mean(tp / (tp + fn + eps))),
        "specificity": float(np.mean(tn / (tn + fp + eps))),
        "brier": float(np.mean([brier_score_loss(y[:, k], p[:, k]) for k in range(y.shape[1])])),
        "log_loss": float(np.mean([log_loss(y[:, k], pc[:, k], labels=[0, 1]) for k in range(y.shape[1])])),
    }


def expected_calibration_error(y, p, n_bins=10):
    """ECE over all (record, label) pairs with equal-width bins; 0 = perfectly calibrated."""
    y, p = np.asarray(y, float).ravel(), np.asarray(p, float).ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def fit_temperature(y, p, lo=0.05, hi=20.0):
    """Single temperature T>0 minimising binary cross-entropy of sigmoid(logit(p)/T)."""
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, float).ravel()
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).ravel()

    def nll(t):
        q = np.clip(1.0 / (1.0 + np.exp(-z / t)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x)


def apply_temperature(p, t):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return 1.0 / (1.0 + np.exp(-z / t))


def balanced_accuracy_mcc(y, p, thr):
    """Macro balanced accuracy and macro Matthews correlation at given thresholds, plus the
    accuracy of always predicting the majority value of every label (the trivial baseline)."""
    from sklearn.metrics import matthews_corrcoef
    pred = (p >= thr).astype(int)
    y = y.astype(int)
    ba, mcc = [], []
    for k in range(y.shape[1]):
        tp = ((pred[:, k] == 1) & (y[:, k] == 1)).sum(); fn = ((pred[:, k] == 0) & (y[:, k] == 1)).sum()
        tn = ((pred[:, k] == 0) & (y[:, k] == 0)).sum(); fp = ((pred[:, k] == 1) & (y[:, k] == 0)).sum()
        ba.append(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)))
        mcc.append(matthews_corrcoef(y[:, k], pred[:, k]) if len(np.unique(pred[:, k])) > 1 and len(np.unique(y[:, k])) > 1 else 0.0)
    prev = y.mean(axis=0)
    return {"balanced_accuracy": float(np.mean(ba)), "mcc": float(np.mean(mcc)),
            "majority_baseline_accuracy": float(np.mean(np.maximum(prev, 1 - prev)))}


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(y, p):
    """Logistic recalibration q = sigmoid(a * logit(p) + b) for ONE label column; returns (a, b).
    Unlike a single temperature, the intercept b corrects a shift in the base rate (e.g. caused by a positive-class-weighted loss)."""
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    m = LogisticRegression(C=1e4, max_iter=2000).fit(_logit(p)[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def apply_platt(p, a, b):
    return 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))


def binary_entropy(p):
    """Elementwise binary entropy in nats (0 at p in {0,1}, ln 2 at p = 0.5)."""
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def greedy_ensemble(preds_val, y_val, max_iter=25, min_gain=1e-9):
    """Caruana-style greedy ensemble selection on the VALIDATION fold: start from the best single model, then
    repeatedly add (with replacement) the model that most improves validation macro AUROC by at least min_gain; stop otherwise
    (a min_gain above zero stops the ensemble from fitting validation noise).
    Returns weights (dict name -> weight, summing to 1). The validation AUROC of the result is never below the best single model."""
    names = list(preds_val)
    scores = {n: macro_auc(y_val, preds_val[n]) for n in names}
    first = max(names, key=lambda n: (scores[n], n))
    counts, total, best = {first: 1}, preds_val[first].astype(float).copy(), scores[first]
    for _ in range(max_iter):
        k = sum(counts.values())
        cand = {n: macro_auc(y_val, (total + preds_val[n]) / (k + 1)) for n in names}
        n_best = max(cand, key=lambda n: (cand[n], n))
        if cand[n_best] <= best + min_gain:
            break
        counts[n_best] = counts.get(n_best, 0) + 1
        total = total + preds_val[n_best]
        best = cand[n_best]
    k = sum(counts.values())
    return {n: c / k for n, c in counts.items()}


def blend(preds, weights):
    """Weighted average of probability matrices."""
    return sum(w * np.asarray(preds[n], float) for n, w in weights.items())


def train_converged(val_curve, window=3, tol=0.003):
    """True when validation AUROC improved by less than tol over the last `window` epochs (curve too short -> False)."""
    v = np.asarray(val_curve, float)
    if len(v) <= window:
        return False
    return bool(v[-1] - v[-1 - window] < tol)


def _patient_groups(patients):
    uniq = np.unique(patients)
    return uniq, {u: np.flatnonzero(patients == u) for u in uniq}


def _auc_groups(p):
    """Tie-groups of a score vector: (group id per record, number of groups)."""
    _, inv = np.unique(p, return_inverse=True)
    return inv, int(inv.max()) + 1 if len(inv) else 0


def _weighted_auc_from_groups(y, inv, n_groups, w):
    """Weighted AUROC (ties count one half) from precomputed tie-groups."""
    pos = np.bincount(inv, weights=w * (y == 1), minlength=n_groups)
    neg = np.bincount(inv, weights=w * (y == 0), minlength=n_groups)
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return np.nan
    neg_before = np.cumsum(neg) - neg
    return float((pos * (neg_before + 0.5 * neg)).sum() / (P * N))


def weighted_macro_auc(y, p, w=None):
    """Macro AUROC with non-negative record weights (equals sklearn roc_auc_score(sample_weight=w))."""
    y = np.asarray(y)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    out = []
    for k in range(y.shape[1]):
        inv, g = _auc_groups(np.asarray(p)[:, k])
        out.append(_weighted_auc_from_groups(y[:, k], inv, g, w))
    return float(np.nanmean(out)) if not np.isnan(out).any() else float("nan")


def patient_bootstrap(y, pa, pb, patients, n_boot=1000, seed=0):
    """Bootstrap over PATIENTS (fast: resamples are patient-count weights on the records).
    Returns CI for model A, model B and the paired difference A-B plus a two-sided bootstrap p-value
    (smallest possible value is 1/n_boot, so use n_boot >= 20 * number of Holm-corrected comparisons)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(np.asarray(patients), return_inverse=True)
    m, K = len(uniq), y.shape[1]
    ga = [_auc_groups(np.asarray(pa)[:, k]) for k in range(K)]
    gb = [_auc_groups(np.asarray(pb)[:, k]) for k in range(K)]
    a_vals, b_vals, tries = [], [], 0
    while len(a_vals) < n_boot and tries < n_boot * 20:
        tries += 1
        counts = np.bincount(rng.integers(0, m, m), minlength=m).astype(float)
        w = counts[inverse]
        va = [_weighted_auc_from_groups(y[:, k], ga[k][0], ga[k][1], w) for k in range(K)]
        if np.isnan(va).any():
            continue
        vb = [_weighted_auc_from_groups(y[:, k], gb[k][0], gb[k][1], w) for k in range(K)]
        a_vals.append(float(np.mean(va)))
        b_vals.append(float(np.mean(vb)))
    a, b = np.asarray(a_vals), np.asarray(b_vals)
    d = a - b
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"a_ci": np.percentile(a, [2.5, 97.5]), "b_ci": np.percentile(b, [2.5, 97.5]),
            "diff_ci": np.percentile(d, [2.5, 97.5]), "diff_mean": float(d.mean()),
            "p_value": float(min(max(p, 1.0 / len(d)), 1.0)), "n_boot": len(d)}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def fit_status(train_score, val_score, under_thresh=0.80, gap_tol=0.05):
    """Diagnose fit quality from train and validation scores (higher = better)."""
    if train_score < under_thresh and val_score < under_thresh:
        return "UNDERFIT"
    if train_score - val_score > gap_tol:
        return "OVERFIT"
    return "OK"


# ----------------------------------------------------------------------------
# Data audits ("red flag" detectors)
# ----------------------------------------------------------------------------
def derive_limb_leads(I, II):
    """Einthoven / Goldberger relations: returns (III, aVR, aVL, aVF) from leads I and II."""
    return II - I, -(I + II) / 2.0, I - II / 2.0, II - I / 2.0


def limb_consistency(X):
    """Relative residual of the limb-lead identities (0 = leads III, aVR, aVL, aVF are exact
    combinations of I and II, as in real ECGs). X: (n, time, 12)."""
    X = np.asarray(X, dtype=np.float64)
    III, aVR, aVL, aVF = derive_limb_leads(X[:, :, 0], X[:, :, 1])
    num = sum(np.abs(a - X[:, :, k]).mean() for a, k in zip((III, aVR, aVL, aVF), (2, 3, 4, 5)))
    den = sum(np.abs(X[:, :, k]).mean() for k in (2, 3, 4, 5)) + 1e-12
    return float(num / den)


def signal_rank(X, lead_set, tol=5e-3, max_records=500):
    """Number of linearly independent signals in a lead set: the median over records of the
    numerical rank of the (time x leads) matrix. Per-record (not pooled) so that a few
    records with a disconnected lead cannot inflate the rank."""
    idx = lead_indices(lead_set)
    A = np.asarray(X, dtype=np.float64)[:max_records][:, :, idx]
    ranks = []
    for rec in A:
        sv = np.linalg.svd(rec, compute_uv=False)
        ranks.append(int((sv > tol * max(sv[0], 1e-12)).sum()))
    return int(np.median(ranks))


def audit_signals(X, extreme=10.0):
    flat = (X.std(axis=1) < 1e-6)
    flat_leads = int(flat.sum())
    flat_records = int(flat.any(axis=1).sum())
    keys = [hash(x[::50].tobytes()) for x in X]
    return {"n_records": int(len(X)), "n_nan": int(np.isnan(X).sum()), "n_inf": int(np.isinf(X).sum()),
            "flat_leads": flat_leads, "records_with_flat_lead": flat_records,
            "records_extreme_amplitude": int((np.abs(np.nan_to_num(X)).max(axis=(1, 2)) > extreme).sum()),
            "duplicate_records": int(len(keys) - len(set(keys)))}


def audit_split(meta, Y, fold_col="strat_fold", patient_col="patient_id"):
    leak = meta.groupby(patient_col)[fold_col].nunique()
    prev = pd.DataFrame(Y, columns=SUPERCLASSES).groupby(meta[fold_col].values).mean()
    return {"patients_in_multiple_folds": int((leak > 1).sum()),
            "max_prevalence_gap_across_folds": float((prev.max() - prev.min()).max()),
            "records_per_fold": meta[fold_col].value_counts().sort_index().to_dict(),
            "label_cardinality": float(Y.sum(axis=1).mean()),
            "min_positives_per_class": int(Y.sum(axis=0).min())}


def audit_features(df):
    arr = df.values
    return {"n_features": int(df.shape[1]), "nan_cells": int(np.isnan(arr).sum()),
            "inf_cells": int(np.isinf(arr).sum()),
            "constant_features": int((np.nanvar(arr, axis=0) < 1e-12).sum()),
            "features_with_over_5pct_nan": int((np.isnan(arr).mean(axis=0) > 0.05).sum())}


# ----------------------------------------------------------------------------
# Synthetic ECG generator (fallback so the notebook runs without the dataset)
# ----------------------------------------------------------------------------
_SCP_ROWS = [  # code, diagnostic, diagnostic_class
    ("NORM", 1, "NORM"), ("IMI", 1, "MI"), ("AMI", 1, "MI"), ("NDT", 1, "STTC"), ("ISC_", 1, "STTC"),
    ("CRBBB", 1, "CD"), ("LAFB", 1, "CD"), ("LVH", 1, "HYP"), ("SR", 0, None), ("SARRH", 0, None)]
_SCP_FOR = {"NORM": ["NORM"], "MI": ["IMI", "AMI"], "STTC": ["NDT", "ISC_"], "CD": ["CRBBB", "LAFB"], "HYP": ["LVH"]}
_R_GAIN = np.array([0.8, 1.0, 0.5, -0.6, 0.4, 0.8, 0.25, 0.4, 0.6, 0.9, 1.0, 0.8])
_S_GAIN = np.array([0.15, 0.2, 0.2, 0.1, 0.2, 0.2, 0.9, 0.7, 0.4, 0.25, 0.15, 0.1])
_T_GAIN = np.array([0.3, 0.35, 0.15, -0.25, 0.1, 0.25, 0.1, 0.3, 0.4, 0.4, 0.35, 0.3])


def synthetic_scp_statements():
    return pd.DataFrame(_SCP_ROWS, columns=["code", "diagnostic", "diagnostic_class"]).set_index("code")


def _gauss(t, centers, width):
    return np.exp(-0.5 * ((t[:, None] - centers[None, :]) / width) ** 2).sum(axis=1)


def synth_record(labels, rng, fs=FS, n=N_SAMPLES):
    """One synthetic 12-lead ECG; morphology depends on the class labels."""
    t = np.arange(n) / fs
    hr = rng.uniform(55, 100)
    rr = (60 / hr) * (1 + rng.normal(0, 0.04, 30))
    beats = rng.uniform(0.2, 60 / hr) + np.cumsum(rr)
    beats = beats[beats < n / fs - 0.5]
    r, s, tg = _R_GAIN.copy(), _S_GAIN.copy(), _T_GAIN.copy()
    q = np.full(12, 0.05)
    st = np.zeros(12)
    qrs_w = 0.012
    rprime = np.zeros(12)
    norm, mi, sttc, cd, hyp = labels
    if mi:
        region = [1, 2, 5] if rng.random() < 0.5 else [6, 7, 8, 9]
        q[region] += 0.3
        st[region] += 0.22
        tg[region] *= -0.6
    if sttc:
        lat = [0, 4, 9, 10, 11]
        st[lat] -= 0.16
        tg[lat] *= -0.5 if rng.random() < 0.5 else 0.2
    if cd:
        qrs_w = 0.026
        if rng.random() < 0.5:
            rprime[[6, 7]] = 0.5
    if hyp:
        r[[4, 10, 11]] *= 1.7
        s[[6, 7]] *= 2.2
    scale = rng.uniform(0.8, 1.3)
    sig = np.zeros((n, 12))
    for j in range(12):
        sig[:, j] = (0.12 * abs(tg[j] + 0.1) * _gauss(t, beats - 0.16, 0.025)
                     - q[j] * abs(r[j]) * _gauss(t, beats - 0.03, qrs_w)
                     + r[j] * _gauss(t, beats, qrs_w)
                     - s[j] * _gauss(t, beats + 0.03, qrs_w)
                     + rprime[j] * _gauss(t, beats + 0.07, qrs_w)
                     + st[j] * _gauss(t, beats + 0.12, 0.04)
                     + tg[j] * _gauss(t, beats + 0.30, 0.06))
    sig *= scale
    sig += 0.1 * np.sin(2 * np.pi * rng.uniform(0.2, 0.4) * t + rng.uniform(0, 6.28))[:, None]
    sig += rng.normal(0, 0.03, sig.shape)
    # real ECGs derive III and the augmented leads from I and II; do the same here
    sig[:, 2], sig[:, 3], sig[:, 4], sig[:, 5] = derive_limb_leads(sig[:, 0], sig[:, 1])
    return sig.astype(np.float32)


def make_synthetic(n=2500, seed=0, label_noise=0.03, flat_lead_rate=0.003):
    """Return (X, meta, scp_statements) mimicking the PTB-XL structure."""
    rng = np.random.default_rng(seed)
    scp = synthetic_scp_statements()
    n_pat = max(int(n * 0.87), 10)
    patient_fold = rng.permutation(np.arange(n_pat) % 10 + 1)
    patients = rng.integers(0, n_pat, n)
    patients[:n_pat] = rng.permutation(n_pat)[:min(n_pat, n)]
    X = np.zeros((n, N_SAMPLES, 12), dtype=np.float32)
    true_labels = np.zeros((n, 5), dtype=int)
    codes = []
    for i in range(n):
        if rng.random() < 0.44:
            lab = np.array([1, 0, 0, 0, 0])
        else:
            lab = np.zeros(5, dtype=int)
            while lab.sum() == 0:
                lab = np.array([0] + [int(rng.random() < p) for p in (0.35, 0.32, 0.28, 0.16)])
        X[i] = synth_record(lab, rng)
        if rng.random() < flat_lead_rate:
            X[i][:, rng.integers(0, 12)] = 0.0                  # electrode failure
        true_labels[i] = lab
        shown = lab.copy()
        if rng.random() < label_noise:                          # report/label noise
            k = rng.integers(1, 5)
            shown[k] = 1 - shown[k]
            if shown.sum() == 0:
                shown = lab.copy()
            if shown[1:].sum() > 0:
                shown[0] = 0
        d = {}
        for k, name in enumerate(SUPERCLASSES):
            if shown[k]:
                d[str(rng.choice(_SCP_FOR[name]))] = float(rng.choice([15.0, 35.0, 50.0, 80.0, 100.0]))
        d["SR"] = 0.0
        codes.append(str(d))
    meta = pd.DataFrame({
        "ecg_id": np.arange(1, n + 1), "patient_id": patients, "strat_fold": patient_fold[patients % n_pat],
        "age": np.clip(rng.normal(60, 17, n), 18, 95).round(), "sex": rng.integers(0, 2, n),
        "scp_codes": codes}).set_index("ecg_id")
    return X, meta, scp


# ----------------------------------------------------------------------------
# Deep models (PyTorch is imported lazily)
# ----------------------------------------------------------------------------
def make_resnet1d(in_leads, n_classes=5, widths=(32, 64, 128, 128), blocks=(2, 2, 2, 2), p_drop=0.2):
    import torch.nn as nn
    import torch

    class Block(nn.Module):
        def __init__(self, c_in, c_out, stride=1, k=7):
            super().__init__()
            self.conv1 = nn.Conv1d(c_in, c_out, k, stride, k // 2, bias=False)
            self.bn1 = nn.BatchNorm1d(c_out)
            self.conv2 = nn.Conv1d(c_out, c_out, k, 1, k // 2, bias=False)
            self.bn2 = nn.BatchNorm1d(c_out)
            self.drop = nn.Dropout(p_drop)
            self.short = None
            if stride != 1 or c_in != c_out:
                self.short = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))

        def forward(self, x):
            y = self.drop(torch.relu(self.bn1(self.conv1(x))))
            y = self.bn2(self.conv2(y))
            return torch.relu(y + (x if self.short is None else self.short(x)))

    class ResNet1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv1d(in_leads, widths[0], 15, 2, 7, bias=False),
                                      nn.BatchNorm1d(widths[0]), nn.ReLU())
            layers, c_in = [], widths[0]
            for i, (w, nb) in enumerate(zip(widths, blocks)):
                for j in range(nb):
                    layers.append(Block(c_in, w, stride=2 if (j == 0 and i > 0) else 1))
                    c_in = w
            self.layers = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(p_drop),
                                      nn.Linear(c_in, n_classes))

        def forward(self, x):
            return self.head(self.layers(self.stem(x)))

    return ResNet1D()


def make_cnn1d(in_leads, n_classes=5, widths=(32, 64, 128, 128), p_drop=0.3):
    import torch.nn as nn
    layers, c_in = [], in_leads
    for w in widths:
        layers += [nn.Conv1d(c_in, w, 7, padding=3, bias=False), nn.BatchNorm1d(w), nn.ReLU(), nn.MaxPool1d(2)]
        c_in = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(p_drop),
                         nn.Linear(c_in, n_classes))


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


TRAIN_DEFAULTS = {"batch": 64, "amp": False, "gpu_resident": False}   # the notebook raises these on a GPU (bf16 autocast, data kept on the device)


def train_deep(model, Xtr, Ytr, Xva, Yva, epochs=30, lr=1e-3, wd=1e-2, batch=None, patience=6,
               device="cpu", seed=0, augment=True, verbose=True, mask_fn=None, soft=None, extra_loss=None, amp=None):
    """Train with weighted BCE, AdamW, one-cycle LR and early stopping on validation macro AUROC.
    Xtr: (N, T, C) float32. Returns (model_with_best_weights, history dict)."""
    import torch
    import torch.nn as nn
    set_seed(seed)
    batch = int(batch or TRAIN_DEFAULTS["batch"])
    use_amp = bool(TRAIN_DEFAULTS["amp"] if amp is None else amp) and str(device).startswith("cuda")
    model = model.to(device)
    xt = torch.tensor(np.transpose(Xtr, (0, 2, 1)).copy())
    yt = torch.tensor(Ytr if soft is None else soft, dtype=torch.float32)      # soft targets (distillation) replace the hard labels in the loss only
    if TRAIN_DEFAULTS["gpu_resident"] and str(device) != "cpu":
        xt, yt = xt.to(device), yt.to(device)                                  # the whole training set lives on the GPU: no host-to-device copy per step
    xv = torch.tensor(np.transpose(Xva, (0, 2, 1)).copy())
    pos = Ytr.sum(axis=0)
    pos_weight = torch.tensor((len(Ytr) - pos) / np.maximum(pos, 1), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = max(epochs * int(np.ceil(len(xt) / batch)), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "val_loss": [], "val_auroc": [], "train_auroc": []}
    best, best_state, bad = -1.0, None, 0
    val_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        total = 0.0
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            xb, yb = xt[idx.to(xt.device)].to(device), yt[idx.to(yt.device)].to(device)
            if augment:
                xb = xb * (1 + 0.1 * (torch.rand(len(xb), 1, 1, device=device) * 2 - 1))
                xb = xb + 0.01 * torch.randn_like(xb)
                shift = int(torch.randint(-50, 51, (1,), generator=g))
                xb = torch.roll(xb, shifts=shift, dims=2)
            if mask_fn is not None:          # e.g. random lead dropout: (B, C, T) -> (B, C, T)
                xb = mask_fn(xb)
            opt.zero_grad()
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.bfloat16, enabled=use_amp):
                out_ = model(xb)
            loss = loss_fn(out_.float(), yb)
            if extra_loss is not None:        # e.g. a sparsity penalty on learned lead gates: callable(model) -> scalar tensor
                loss = loss + extra_loss(model)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        pv = predict_deep(model, Xva, device)
        ptr = predict_deep(model, Xtr[:min(len(Xtr), 2000)], device)
        with torch.no_grad():
            vl = float(val_loss_fn(torch.logit(torch.tensor(np.clip(pv, 1e-6, 1 - 1e-6))).to(device),
                                   torch.tensor(Yva, dtype=torch.float32, device=device)))
        va = macro_auc(Yva, pv)
        hist["train_loss"].append(total / len(xt))
        hist["val_loss"].append(vl)
        hist["val_auroc"].append(va)
        hist["train_auroc"].append(macro_auc(Ytr[:len(ptr)], ptr))
        if verbose:
            print("  epoch %2d  train_loss %.4f  val_loss %.4f  val_AUROC %.4f" % (ep + 1, hist["train_loss"][-1], vl, va))
        if va > best + 1e-4:
            best, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_val_auroc"] = best
    hist["best_epoch"] = int(np.argmax(hist["val_auroc"])) + 1
    return model, hist


def predict_deep(model, X, device="cpu", batch=256):
    import torch
    model.eval()
    x = torch.tensor(np.transpose(X, (0, 2, 1)).copy())
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(torch.sigmoid(model(x[i:i + batch].to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 5))


# ============================================================================
# Master-notebook extensions (all unit-tested in ecg_tests.py)
# ============================================================================
MI_TERRITORIES = {"anterior": {"AMI", "ASMI", "ALMI"}, "inferior": {"IMI", "ILMI", "IPMI", "IPLMI"},
                  "lateral": {"LMI", "ALMI", "ILMI", "IPLMI"}, "posterior": {"PMI", "IPMI", "IPLMI"}}
TERRITORY_LEADS = {"anterior": ["V1", "V2", "V3", "V4"], "inferior": ["II", "III", "aVF"],
                   "lateral": ["I", "aVL", "V5", "V6"], "posterior": ["V1", "V2", "V3"]}


def build_soft_labels(db_kept, scp_statements, floor=0.1):
    """Soft targets from the SCP likelihoods: for each superclass the largest likelihood/100 among its statements
    (at least `floor` when the statement is present, 0 when absent). `(soft > 0)` equals the hard label matrix."""
    cmap = code_to_superclass_map(scp_statements)
    S = np.zeros((len(db_kept), len(SUPERCLASSES)), np.float32)
    for i, d in enumerate(db_kept["scp_dict"].values):
        for c, v in d.items():
            if c in cmap:
                v = float(v)
                v = 100.0 if not np.isfinite(v) else v
                k = SUPERCLASSES.index(cmap[c])
                S[i, k] = max(S[i, k], max(v / 100.0, floor))
    return np.clip(S, 0.0, 1.0)


def territory_labels(db_kept):
    """Boolean vector per MI territory (anterior, inferior, lateral, posterior) from the SCP sub-statements."""
    return {name: np.array([any(c in codes for c in d) for d in db_kept["scp_dict"].values], dtype=bool)
            for name, codes in MI_TERRITORIES.items()}


# ---- conformal prediction (class-conditional / Mondrian split conformal, one binary problem per label) ----
def conformal_calibrate(y, p, alpha=0.1):
    """Thresholds q[k, 0] (on p, for true negatives) and q[k, 1] (on 1-p, for true positives) so that a label is included
    in the prediction set with finite-sample probability >= 1 - alpha for each class and each true label."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    K = y.shape[1]
    q = np.full((K, 2), np.inf)
    for k in range(K):
        for lab in (0, 1):
            s = (1.0 - p[y[:, k] == lab, k]) if lab == 1 else p[y[:, k] == lab, k]
            n = len(s)
            if n == 0:
                continue
            level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
            q[k, lab] = np.quantile(s, level, method="higher")
    return q


def conformal_sets(p, q):
    """Boolean (N, K) arrays (in0, in1): is label 0 / label 1 inside the prediction set."""
    p = np.asarray(p, float)
    return p <= q[:, 0][None, :], (1.0 - p) <= q[:, 1][None, :]


def conformal_summary(y, in0, in1):
    """Per class: coverage of true positives and true negatives, and shares of singleton / both / empty sets."""
    y = np.asarray(y).astype(int)
    rows = []
    for k in range(y.shape[1]):
        cov1 = in1[y[:, k] == 1, k].mean() if (y[:, k] == 1).any() else np.nan
        cov0 = in0[y[:, k] == 0, k].mean() if (y[:, k] == 0).any() else np.nan
        single = in0[:, k] ^ in1[:, k]
        rows.append({"coverage_pos": cov1, "coverage_neg": cov0, "singleton": single.mean(),
                     "both": (in0[:, k] & in1[:, k]).mean(), "empty": (~in0[:, k] & ~in1[:, k]).mean()})
    return pd.DataFrame(rows, index=SUPERCLASSES[:y.shape[1]])


# ---- clinical utility ----
def net_benefit(y, p, thresholds):
    """Decision-curve net benefit: TP/n - FP/n * t/(1-t) at each threshold t in (0, 1)."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    n, out = len(y), []
    for t in thresholds:
        pred = p >= t
        out.append(((pred & (y == 1)).sum() - ((pred & (y == 0)).sum()) * t / (1.0 - t)) / n)
    return np.array(out)


def net_benefit_all(y, thresholds):
    """Net benefit of treating everybody."""
    prev = np.mean(np.asarray(y).astype(int))
    t = np.asarray(thresholds, float)
    return prev - (1 - prev) * t / (1 - t)


def sens_at_spec(y, p, spec=0.95):
    """Sensitivity at the threshold that gives at least `spec` specificity on this data (positive iff p > threshold)."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    neg, pos = p[y == 0], p[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return np.nan
    thr = np.quantile(neg, spec, method="higher")
    return float(np.mean(pos > thr))


# ---- robustness perturbations ----
def perturb(X, kind, level, seed=0, fs=FS):
    """Return a perturbed COPY of X (N, T, 12). kind: 'lead_off' (level = lead index set to zero), 'noise' (level = SNR in dB),
    'wander' (level = amplitude in units of each lead's std, 0.3 Hz sinusoid), 'scale' (level = gain)."""
    X = np.asarray(X, np.float32)
    rng = np.random.default_rng(seed)
    out = X.copy()
    if kind == "lead_off":
        out[:, :, int(level)] = 0.0
    elif kind == "noise":
        sd = X.std(axis=1, keepdims=True) + 1e-12
        out = out + (rng.standard_normal(X.shape) * sd / (10 ** (level / 20.0))).astype(np.float32)
    elif kind == "wander":
        t = np.arange(X.shape[1]) / fs
        ph = rng.uniform(0, 2 * np.pi, (X.shape[0], 1, 1))
        out = out + (level * X.std(axis=1, keepdims=True) * np.sin(2 * np.pi * 0.3 * t[None, :, None] + ph)).astype(np.float32)
    elif kind == "scale":
        out = out * np.float32(level)
    else:
        raise ValueError("unknown perturbation %r" % kind)
    return out.astype(np.float32)


# ---- linear lead reconstruction (instantaneous map, as in EASI / inverse-Dower style systems) ----
def fit_lead_reconstruction(Xtr, src_idx, ridge=1e-4, max_rows=300000, seed=0):
    src_idx = list(src_idx)
    A = Xtr[:, :, src_idx].reshape(-1, len(src_idx)).astype(np.float64)
    B = Xtr.reshape(-1, Xtr.shape[2]).astype(np.float64)
    if len(A) > max_rows:
        sel = np.random.default_rng(seed).choice(len(A), max_rows, replace=False)
        A, B = A[sel], B[sel]
    A = np.hstack([A, np.ones((len(A), 1))])
    G = A.T @ A
    G += ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    return {"W": np.linalg.solve(G, A.T @ B), "src_idx": src_idx}


def apply_lead_reconstruction(X, model):
    src = model["src_idx"]
    A = np.concatenate([X[:, :, src], np.ones(X.shape[:2] + (1,), X.dtype)], axis=2)
    out = (A @ model["W"]).astype(np.float32)
    out[:, :, src] = X[:, :, src]                      # measured leads are kept exactly
    return out


def reconstruction_r2(X, Xhat):
    sse = ((X - Xhat) ** 2).sum(axis=(0, 1))
    sst = ((X - X.mean(axis=(0, 1), keepdims=True)) ** 2).sum(axis=(0, 1)) + 1e-12
    return 1.0 - sse / sst


# ---- exact Shapley values from a table of subset values ----
def _popcount_table(n):
    return np.array([bin(i).count("1") for i in range(1 << n)])


def shapley_from_table(v, n):
    """Exact Shapley values of n players from v[mask] (mask = bit i set means player i is present). v may have extra columns."""
    from math import factorial
    v = np.asarray(v, float)
    assert v.shape[0] == (1 << n)
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    pc, idx = _popcount_table(n), np.arange(1 << n)
    phi = np.zeros((n,) + v.shape[1:])
    for i in range(n):
        m = idx[((idx >> i) & 1) == 0]
        wt = w[pc[m]].reshape((-1,) + (1,) * (v.ndim - 1))
        phi[i] = (wt * (v[m | (1 << i)] - v[m])).sum(axis=0)
    return phi


def best_subset_by_size(v, n):
    """For each k = 1..n the subset (bit mask) with the highest value v[mask]."""
    v, pc = np.asarray(v, float), _popcount_table(n)
    out = []
    for k in range(1, n + 1):
        cand = np.where(pc == k)[0]
        m = int(cand[np.argmax(v[cand])])
        out.append((k, m, float(v[m])))
    return out


def greedy_forward_from_table(v, n):
    """Greedy forward selection path: at each step add the player with the best resulting value."""
    v, mask, path = np.asarray(v, float), 0, []
    for _ in range(n):
        best_i = max((i for i in range(n) if not (mask >> i) & 1), key=lambda i: v[mask | (1 << i)])
        mask |= 1 << best_i
        path.append((best_i, mask, float(v[mask])))
    return path


def mask_to_leads(mask, n=12):
    return [i for i in range(n) if (mask >> i) & 1]


def fit_saturating(x, y, a_max=1.0):
    """Fit y = a - b * exp(-c * x) (a = plateau, capped at a_max because an AUROC cannot exceed 1).
    For fixed c it is linear in (a, b), so c is found on a grid."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    best = None
    for c in np.logspace(-2, 1.2, 400):
        e = np.exp(-c * x)
        A = np.stack([np.ones_like(x), -e], 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if coef[0] > a_max:
            coef = np.array([a_max, np.linalg.lstsq(-e[:, None], y - a_max, rcond=None)[0][0]])
        sse = float(((A @ coef - y) ** 2).sum())
        if best is None or sse < best[0] - 1e-15:
            best = (sse, coef[0], coef[1], c)
    return {"a": float(best[1]), "b": float(best[2]), "c": float(best[3]), "sse": best[0]}


def saturating_predict(params, x):
    return params["a"] - params["b"] * np.exp(-params["c"] * np.asarray(x, float))


def bootstrap_auc_ci(y, p, patients, n_boot=1000, seed=0):
    """Patient-level bootstrap CI for the macro AUROC of ONE model (columns with a single class in a resample are skipped)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(np.asarray(patients), return_inverse=True)
    m, K = len(uniq), y.shape[1]
    g = [_auc_groups(np.asarray(p)[:, k]) for k in range(K)]
    vals = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, m, m), minlength=m).astype(float)[inverse]
        a = [_weighted_auc_from_groups(y[:, k], g[k][0], g[k][1], w) for k in range(K)]
        a = [x for x in a if not np.isnan(x)]
        if a:
            vals.append(float(np.mean(a)))
    vals = np.asarray(vals)
    return float(vals.mean()) if len(vals) else float("nan"), (np.percentile(vals, [2.5, 97.5]) if len(vals) else np.array([np.nan, np.nan]))


# ---- extra deep-learning pieces ----
def make_dscnn1d(in_leads, n_classes=5, widths=(16, 32, 48, 64), p_drop=0.2):
    """Depthwise-separable 1D CNN (far fewer parameters and multiply-adds than make_cnn1d)."""
    import torch.nn as nn
    layers = [nn.Conv1d(in_leads, widths[0], 7, padding=3, bias=False), nn.BatchNorm1d(widths[0]), nn.ReLU(), nn.MaxPool1d(2)]
    c_in = widths[0]
    for w in widths[1:]:
        layers += [nn.Conv1d(c_in, c_in, 7, padding=3, groups=c_in, bias=False), nn.Conv1d(c_in, w, 1, bias=False),
                   nn.BatchNorm1d(w), nn.ReLU(), nn.MaxPool1d(2)]
        c_in = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(p_drop), nn.Linear(c_in, n_classes))


def make_gated_cnn1d(in_leads, widths=(32, 64, 128, 128), n_classes=5):
    """CNN with one learnable gate per input lead. Effective gate = sigmoid(w) / max(sigmoid(w)) (scale-free, so batch
    normalisation cannot undo a sparsity penalty). `.penalty()` is in [0, 1]: 1 when all leads are equally open."""
    import torch
    import torch.nn as nn

    class GatedCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.full((in_leads,), 2.0))
            self.net = make_cnn1d(in_leads, n_classes, widths)

        def gates(self):
            g = torch.sigmoid(self.logits)
            return g / g.max()

        def forward(self, x):
            return self.net(x * self.gates()[None, :, None])

        def penalty(self):
            return (self.gates().sum() - 1.0) / max(in_leads - 1, 1)
    return GatedCNN()


def make_random_lead_mask(n_leads=12, min_keep=1, p_full=0.2, seed=0):
    """mask_fn for train_deep: zero a random subset of leads per record (all leads kept with probability p_full)."""
    import torch
    g = torch.Generator().manual_seed(seed)

    def fn(xb):
        B, C, _ = xb.shape
        keep = torch.rand(B, C, generator=g) < torch.rand(B, 1, generator=g)
        for b in torch.nonzero(keep.sum(1) < min_keep).flatten().tolist():
            keep[b, torch.randperm(C, generator=g)[:min_keep]] = True
        keep[torch.rand(B, generator=g) < p_full] = True
        return xb * keep.to(xb.dtype).to(xb.device).unsqueeze(2)
    return fn


def predict_masked_many(model, X, masks, device="cpu", batch=512):
    """Predictions for many lead subsets at once: X (N, T, C), masks = list of bool arrays (C,). Returns (len(masks), N, n_classes)."""
    import torch
    model.eval()
    x = torch.tensor(np.transpose(X, (0, 2, 1)).copy()).to(device)
    out = []
    with torch.no_grad():
        for m in masks:
            mt = torch.tensor(np.asarray(m, np.float32), device=device)[None, :, None]
            out.append(np.concatenate([torch.sigmoid(model(x[i:i + batch] * mt)).cpu().numpy() for i in range(0, len(x), batch)]))
    return np.stack(out)


def nt_xent_loss(z1, z2, temperature=0.2):
    """SimCLR NT-Xent loss for two batches of embeddings (B, D) where row i of z1 and z2 form a positive pair."""
    import torch
    import torch.nn.functional as F
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    B = z1.shape[0]
    sim = z @ z.T / temperature
    sim = sim.masked_fill(torch.eye(2 * B, dtype=torch.bool, device=z.device), float("-inf"))
    target = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    return F.cross_entropy(sim, target)


def count_macs(model, n_leads, n_samples=N_SAMPLES):
    """Multiply-accumulate operations of one forward pass for one record (convolution and linear layers)."""
    import torch
    import torch.nn as nn
    total, hooks = [0], []

    def conv_hook(m, inp, out):
        total[0] += int(out.shape[1] * out.shape[2] * (m.in_channels // m.groups) * m.kernel_size[0])

    def lin_hook(m, inp, out):
        total[0] += int(m.in_features * m.out_features)
    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, n_leads, n_samples))
    for h in hooks:
        h.remove()
    model.train(was_training)
    return total[0]
