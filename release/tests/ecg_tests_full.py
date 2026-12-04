"""Test suite for ecglib: black-box, white-box (coverage), integration, mutation.

Every individual assertion counts as one test case. The suite is deterministic
(fixed seeds) so a failure can always be reproduced.
"""
import ast
import importlib
import io
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import ecglib as E

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


class Runner:
    """Counts assertions ("cases") and records failures."""

    def __init__(self):
        self.cases, self.fails = 0, []

    def check(self, cond, label=""):
        self.cases += 1
        if not bool(cond):
            self.fails.append(label)

    def raises(self, exc, fn, *args, label="", **kw):
        self.cases += 1
        try:
            fn(*args, **kw)
        except exc:
            return
        except Exception as other:  # wrong exception type
            self.fails.append("%s: wrong exception %r" % (label, other))
            return
        self.fails.append("%s: no exception" % label)


# ============================ BLACK-BOX TESTS ================================
def tb_labels(R, n, seed):
    """Label builder vs an independent oracle on random SCP dictionaries."""
    rng = np.random.default_rng(seed)
    diag = {"NORM": "NORM", "IMI": "MI", "AMI": "MI", "NDT": "STTC", "ISC_": "STTC",
            "CRBBB": "CD", "LAFB": "CD", "LVH": "HYP", "SEHYP": "HYP"}
    rows = [(c, 1, k) for c, k in diag.items()] + [(c, 0, None) for c in ("SR", "SARRH", "AFIB", "SBRAD")]
    rows += [("ODDDX", 1, "UNKNOWNCLASS")]          # diagnostic statement outside the 5 superclasses
    scp = pd.DataFrame(rows, columns=["code", "diagnostic", "diagnostic_class"]).set_index("code")
    pool = list(diag) + ["SR", "SARRH", "AFIB", "SBRAD", "ODDDX", "XYZ", "QQ9"]
    batch = 1000
    for b in range(max(n // batch, 1)):
        recs = []
        for i in range(batch):
            chosen = rng.choice(pool, int(rng.integers(0, 6)), replace=False)
            d = {str(c): float(rng.choice([0, 15, 50, 100])) for c in chosen}
            recs.append(str(d) if rng.random() < 0.5 else d)
        db = pd.DataFrame({"scp_codes": recs}, index=np.arange(batch) + b * batch)
        out, Y = E.build_labels(db, scp)
        kept = {idx: row for idx, row in zip(out.index, Y)}
        for idx, rec in zip(db.index, recs):
            d = ast.literal_eval(rec) if isinstance(rec, str) else rec
            present = {diag[c] for c in d if c in diag}
            if present:
                exp = [int(c in present) for c in E.SUPERCLASSES]
                R.check(idx in kept and list(kept[idx].astype(int)) == exp, "label mismatch")
            else:
                R.check(idx not in kept, "row without diagnosis must be dropped")


def tb_select_leads(R, n, seed):
    rng = np.random.default_rng(seed)
    X = np.tile(np.arange(12, dtype=np.float32), (3, 20, 1))      # value == lead index
    X0 = X.copy()
    for _ in range(n):
        k = int(rng.integers(1, 13))
        names = list(rng.choice(LEAD_NAMES, k, replace=False))
        out = E.select_leads(X, names)
        R.check(out.shape == (3, 20, k), "shape")
        R.check(np.array_equal(out[0, 0], [LEAD_NAMES.index(nm) for nm in names]), "values/order")
    R.check(np.array_equal(X, X0), "input must not be modified")
    for nl, size in ((12, 12), (6, 6), (3, 3), (2, 2), (1, 1)):
        R.check(E.select_leads(X, nl).shape[2] == size, "lead-set size")
    R.check(list(E.select_leads(X, 3)[0, 0]) == [0, 1, 7], "3-lead set is I, II, V2")


def tb_select_leads_errors(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        name = str(rng.choice(LEAD_NAMES))
        R.raises(ValueError, E.lead_indices, [name, name], label="duplicate lead")
        R.raises(ValueError, E.lead_indices, ["I", "V7"], label="unknown lead")


def _random_signal(rng, dc=True):
    t = np.arange(1000) / 100.0
    x = np.zeros(1000)
    for _ in range(3):
        x += rng.uniform(0.3, 1.2) * np.sin(2 * np.pi * rng.uniform(0.8, 35) * t + rng.uniform(0, 6.28))
    if dc:
        x += rng.choice([-1, 1]) * rng.uniform(1, 3)
    return x


def tb_bandpass(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        x, y2 = _random_signal(rng), _random_signal(rng)
        f = E.bandpass(x[None, :, None])
        R.check(f.shape == (1, 1000, 1) and f.dtype == np.float32 and np.isfinite(f).all(), "shape/dtype/finite")
        R.check(abs(float(f.mean())) < 0.12, "DC must be removed")
        a, b = rng.uniform(-2, 2), rng.uniform(-2, 2)
        lhs = E.bandpass((a * x + b * y2)[None, :, None])
        rhs = a * E.bandpass(x[None, :, None]) + b * E.bandpass(y2[None, :, None])
        R.check(np.abs(lhs - rhs).max() < 2e-3, "linearity")
        c = int(rng.integers(200, 800))
        pulse = np.exp(-0.5 * ((np.arange(1000) - c) / 6.0) ** 2)
        g = E.bandpass(pulse[None, :, None])[0, :, 0]
        R.check(abs(int(np.argmax(np.abs(g))) - c) <= 3, "zero phase: peak must not move")


def _auc_oracle(y, p):
    out = []
    for k in range(y.shape[1]):
        pos, neg = p[y[:, k] == 1, k], p[y[:, k] == 0, k]
        gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
        out.append(gt / (len(pos) * len(neg)))
    return float(np.mean(out))


def tb_metrics(R, n, seed):
    rng = np.random.default_rng(seed)
    for i in range(n):
        N = int(rng.integers(20, 60))
        y = (rng.random((N, 5)) < rng.uniform(0.2, 0.6)).astype(int)
        y[:2] = 1
        y[2:4] = 0
        p = rng.random((N, 5))
        if i % 2:
            p = np.round(p, 1)                      # create ties
        a = E.macro_auc(y, p)
        R.check(abs(a - _auc_oracle(y, p)) < 1e-9, "macro AUROC vs oracle")
        perm = rng.permutation(N)
        R.check(abs(E.macro_auc(y[perm], p[perm]) - a) < 1e-12, "row-permutation invariance")
        R.check(abs(E.macro_auc(y, p ** 3 + 1.0) - a) < 1e-12, "monotone-transform invariance")
        R.check(abs(E.macro_auc(y, 1 - p) - (1 - a)) < 1e-12, "complement identity")


def _holm_reference(p):
    m = len(p)
    order = np.argsort(p)
    srt = np.asarray(p)[order]
    adj = np.minimum(np.maximum.accumulate((m - np.arange(m)) * srt), 1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def tb_holm(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        p = rng.random(int(rng.integers(1, 12))) ** 2
        a = E.holm(p)
        R.check((a >= p - 1e-15).all() and (a <= 1 + 1e-15).all(), "adjusted p in [p, 1]")
        R.check(np.allclose(a, _holm_reference(p)), "matches reference")
        R.check((np.diff(a[np.argsort(p)]) >= -1e-12).all(), "monotone in rank order")


def tb_fit_status(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        tr, va = rng.uniform(0.4, 1.0, 2)
        under, gap = rng.uniform(0.6, 0.9), rng.uniform(0.02, 0.1)
        s = E.fit_status(tr, va, under, gap)
        expect = "UNDERFIT" if (tr < under and va < under) else ("OVERFIT" if tr - va > gap else "OK")
        R.check(s == expect, "status table")
        R.check(not (s == "OK" and tr - va > gap), "OK must have a small gap")


def tb_choose_k(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        ks = np.sort(rng.choice(np.arange(3, 80), int(rng.integers(4, 12)), replace=False))
        means, ses = rng.uniform(0.6, 0.95, len(ks)), rng.uniform(0.001, 0.03, len(ks))
        k = E.choose_k_one_se(ks, means, ses)
        best = int(np.argmax(means))
        lim = means[best] - ses[best]
        R.check(k in ks, "k must come from the grid")
        R.check(means[list(ks).index(k)] >= lim - 1e-12, "within one SE of the best")
        R.check(all(means[i] < lim for i, kk in enumerate(ks) if kk < k), "no smaller k qualifies")


def tb_multilabel(R, n, seed):
    rng = np.random.default_rng(seed)
    for i in range(n):
        N = int(rng.integers(40, 80))
        y = (rng.random((N, 5)) < 0.4).astype(int)
        y[:2] = 1
        y[2:4] = 0
        p = rng.random((N, 5))
        thr = rng.uniform(0.3, 0.7, 5)
        m = E.multilabel_metrics(y, p, thr)
        R.check(abs(m["label_accuracy"] - (1 - m["hamming_loss"])) < 1e-12, "accuracy = 1 - hamming")
        R.check(all(0 <= m[k] <= 1 for k in ("macro_auroc", "macro_auprc", "macro_f1", "label_accuracy",
                                              "subset_accuracy", "hamming_loss", "sensitivity", "brier"))
                and m["log_loss"] >= 0, "ranges")
        if i % 4 == 0:
            perfect = E.multilabel_metrics(y, np.where(y == 1, 0.99, 0.01), np.full(5, 0.5))
            R.check(perfect["label_accuracy"] == 1.0 and perfect["subset_accuracy"] == 1.0
                    and perfect["hamming_loss"] == 0.0, "perfect predictions")


def tb_zscore(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N, C = int(rng.integers(5, 20)), 12
        A = rng.normal(rng.normal(0, 2, C), rng.uniform(0.2, 3, C), (N, 50, C)).astype(np.float32)
        A[:, :, 3] = 1.5                                           # constant lead
        B = rng.normal(0, 1, (N, 50, C)).astype(np.float32)
        m, s = E.fit_zscore(A)
        za = E.apply_zscore(A, m, s)
        ok = np.arange(C) != 3
        R.check(np.abs(za[:, :, ok].mean(axis=(0, 1))).max() < 1e-4 and np.abs(za[:, :, ok].std(axis=(0, 1)) - 1).max() < 1e-3,
                "train data standardised")
        R.check(np.isfinite(za).all(), "constant lead must not create NaN")
        R.check(np.allclose(E.apply_zscore(B, m, s), (B - m) / s, atol=1e-5), "uses TRAIN constants on other data")


def tb_limb(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N = int(rng.integers(2, 6)); T = int(rng.integers(20, 80))
        X = rng.normal(0, 1, (N, T, 12))
        X[:, :, 2], X[:, :, 3], X[:, :, 4], X[:, :, 5] = E.derive_limb_leads(X[:, :, 0], X[:, :, 1])
        R.check(E.limb_consistency(X) < 1e-9, "derived limb leads are consistent")
        R.check(E.signal_rank(X, 6) == 2, "6 limb leads carry exactly 2 independent signals")
        R.check(E.signal_rank(X, 12) == 8, "12 leads carry 8 independent signals")
        Xb = X.copy(); Xb[:, :, 4] += rng.normal(0, 1, (N, T))
        R.check(E.limb_consistency(Xb) > 0.05, "broken identity is detected")
        R.check(E.signal_rank(Xb, 6) == 3, "an extra independent lead raises the rank")
        Z = X * 3.0 + 1.0
        R.check(abs(E.derive_limb_leads(X[:, :, 0], X[:, :, 1])[1] - X[:, :, 3]).max() < 1e-9, "aVR = -(I+II)/2")
        R.check(abs(E.derive_limb_leads(Z[:, :, 0] * 0, Z[:, :, 1] * 0)[0]).max() < 1e-12, "zero in -> zero out")


def tb_calibration(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N = int(rng.integers(200, 600))
        p = rng.uniform(0.01, 0.99, N)
        y_cal = (rng.random(N) < p).astype(float)               # perfectly calibrated by construction
        R.check(0.0 <= E.expected_calibration_error(y_cal, p) <= 1.0, "ECE in [0, 1]")
        R.check(E.expected_calibration_error(np.ones(N), np.ones(N)) < 1e-9, "ECE of exact predictions is zero")
        R.check(abs(E.expected_calibration_error(np.zeros(N), np.ones(N) * 0.9999) - 0.9999) < 1e-3, "ECE of confidently wrong predictions is large")
        T = rng.uniform(0.3, 2.0)
        z = np.log(p / (1 - p))
        p_over = 1 / (1 + np.exp(-z * T))                        # over/under-confident version of p
        t_hat = E.fit_temperature(y_cal, p_over)
        R.check(t_hat > 0, "temperature positive")
        q = E.apply_temperature(p_over, t_hat)
        R.check(np.all(np.diff(q[np.argsort(p_over)]) >= -1e-12), "temperature scaling is monotone (ranking unchanged)")
        Y2 = np.stack([y_cal, (rng.random(N) < 0.5).astype(float)], 1)
        P2 = np.stack([p_over, rng.random(N)], 1)
        R.check(abs(E.macro_auc(Y2, P2) - E.macro_auc(Y2, np.stack([E.apply_temperature(p_over, t_hat), P2[:, 1]], 1))) < 1e-9, "AUROC invariant to temperature")
        R.check(abs(E.apply_temperature(p, 1.0) - p).max() < 1e-5, "T=1 is the identity")
        m = E.balanced_accuracy_mcc(Y2, P2, np.array([0.5, 0.5]))
        R.check(0 <= m["balanced_accuracy"] <= 1 and -1 <= m["mcc"] <= 1 and 0.5 <= m["majority_baseline_accuracy"] <= 1, "metric ranges")
        perfect = E.balanced_accuracy_mcc(Y2, Y2, np.array([0.5, 0.5]))
        R.check(abs(perfect["balanced_accuracy"] - 1) < 1e-9 and abs(perfect["mcc"] - 1) < 1e-9, "perfect predictions score 1")


def tb_weighted_auc(R, n, seed):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N, K = int(rng.integers(30, 120)), int(rng.integers(1, 4))
        y = (rng.random((N, K)) < rng.uniform(0.2, 0.8, K)).astype(int)
        y[0], y[1] = 1, 0
        p = np.round(rng.random((N, K)), 1) if rng.random() < 0.5 else rng.random((N, K))   # with / without ties
        w = rng.integers(0, 4, N).astype(float); w[:2] = 1.0
        ref = np.mean([roc_auc_score(y[:, k], p[:, k], sample_weight=w) for k in range(K)])
        R.check(abs(E.weighted_macro_auc(y, p, w) - ref) < 1e-9, "weighted AUROC equals sklearn with sample_weight (ties included)")
        R.check(abs(E.weighted_macro_auc(y, p) - E.macro_auc(y, p)) < 1e-9, "unit weights equal plain AUROC")


def tb_ensemble(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N, K, M = int(rng.integers(60, 200)), int(rng.integers(2, 5)), int(rng.integers(2, 6))
        y = (rng.random((N, K)) < 0.4).astype(int); y[0], y[1] = 1, 0
        preds = {f"m{i}": np.clip(y * rng.uniform(0.05, 0.5) + rng.random((N, K)), 0, 2) / 2 for i in range(M)}
        w = E.greedy_ensemble(preds, y)
        R.check(abs(sum(w.values()) - 1.0) < 1e-9 and all(v > 0 for v in w.values()), "weights positive and sum to 1")
        R.check(set(w) <= set(preds), "weights only on known models")
        best_single = max(E.macro_auc(y, p) for p in preds.values())
        R.check(E.macro_auc(y, E.blend(preds, w)) >= best_single - 1e-9, "validation AUROC of the blend >= best single model")
        wg = E.greedy_ensemble(preds, y, min_gain=0.05)
        R.check(E.macro_auc(y, E.blend(preds, wg)) >= best_single - 1e-9, "blend with a large min_gain still >= best single")
        w2 = E.greedy_ensemble(preds, y)
        R.check(w == w2, "deterministic")
        one = E.blend({"a": preds["m0"]}, {"a": 1.0})
        R.check(np.allclose(one, preds["m0"]), "single-model blend is the model")
        R.check(np.allclose(E.blend(preds, {"m0": 0.5, "m1": 0.5}), (preds["m0"] + preds["m1"]) / 2), "equal blend is the mean")


def tb_converged(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        base = rng.uniform(0.6, 0.9); L = int(rng.integers(5, 40))
        R.check(E.train_converged([base] * L), "flat curve is converged")
        R.check(not E.train_converged(base + np.arange(L) * 0.01), "steeply rising curve is not converged")
        R.check(not E.train_converged([base, base + 0.1]), "too-short curve is not called converged")
        R.check(E.train_converged(list(base + np.arange(L) * 0.01) + [base + L * 0.01] * 4), "plateau after a rise is converged")


def tb_platt(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N = 4000
        p = rng.uniform(0.02, 0.98, N); y = (rng.random(N) < p).astype(int)      # calibrated by construction
        sc, sh = rng.uniform(0.6, 1.8), rng.uniform(-1.5, 1.5)
        q = 1 / (1 + np.exp(-(sc * E._logit(p) + sh)))                          # distorted: sharper/flatter AND base-rate shifted
        a, b = E.fit_platt(y, q)
        R.check(abs(a - 1 / sc) < 0.15, "Platt slope recovers the inverse distortion")
        R.check(abs(b - (-sh / sc)) < 0.35, "Platt intercept recovers the base-rate shift")
        r = E.apply_platt(q, a, b)
        R.check(E.expected_calibration_error(y, r) <= E.expected_calibration_error(y, q) + 1e-9 or abs(sh) < 0.2, "Platt does not worsen ECE")
        R.check(abs(E.macro_auc(y[:, None], q[:, None]) - E.macro_auc(y[:, None], r[:, None])) < 1e-6 or a <= 0, "AUROC unchanged for positive slope")
        R.check(E.fit_platt(np.zeros(50), rng.random(50)) == (1.0, 0.0), "single-class column returns identity")
        R.check(np.allclose(E.apply_platt(p, 1.0, 0.0), np.clip(p, 1e-6, 1 - 1e-6), atol=1e-6), "identity parameters keep probabilities")
        H = E.binary_entropy(np.array([0.0, 1.0, 0.5, 0.2, 0.8]))
        R.check(H[0] < 1e-6 and H[1] < 1e-6 and abs(H[2] - np.log(2)) < 1e-9 and abs(H[3] - H[4]) < 1e-12, "binary entropy properties")


def tb_conformal(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        K = 3
        a_, b_ = rng.uniform(0.4, 2), rng.uniform(0.4, 2)                    # ONE distribution for calibration and test (exchangeability)
        def draw(N):
            p = rng.beta(a_, b_, (N, K)); return p, (rng.random((N, K)) < p).astype(int)
        pc, yc = draw(6000); pt, yt = draw(6000)
        alpha = float(rng.choice([0.05, 0.1, 0.2]))
        q = E.conformal_calibrate(yc, pc, alpha)
        in0, in1 = E.conformal_sets(pt, q)
        S = E.conformal_summary(yt, in0, in1)
        big = [k for k in range(K) if yc[:, k].sum() >= 400 and (1 - yc[:, k]).sum() >= 400]      # enough calibration records per label
        R.check(all(S.coverage_pos.iloc[k] >= 1 - alpha - 0.06 and S.coverage_neg.iloc[k] >= 1 - alpha - 0.06 for k in big), "class-conditional coverage >= 1 - alpha")
        q2 = E.conformal_calibrate(yc, pc, alpha / 2)
        j0, j1 = E.conformal_sets(pt, q2)
        R.check((j0 >= in0).all() and (j1 >= in1).all(), "smaller alpha gives larger sets")
        R.check(np.allclose(S["singleton"] + S["both"] + S["empty"], 1.0), "set types partition the records")
    q = E.conformal_calibrate(np.zeros((50, 1), int), rng.random((50, 1)), 0.1)
    R.check(np.isinf(q[0, 1]), "no calibration positives -> label always included")


def tb_utility(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N = int(rng.integers(200, 1500)); y = (rng.random(N) < rng.uniform(0.05, 0.6)).astype(int)
        if y.sum() == 0 or y.sum() == N:
            continue
        th = np.array([0.05, 0.2, 0.5, 0.8])
        R.check(np.allclose(E.net_benefit(y, y.astype(float), th), y.mean()), "perfect predictor net benefit = prevalence")
        R.check(np.allclose(E.net_benefit(y, np.ones(N), th), E.net_benefit_all(y, th)), "treat-all formula")
        R.check(np.allclose(E.net_benefit(y, np.zeros(N), th), 0.0), "treat-none is zero")
        p = rng.random(N); spec = float(rng.choice([0.8, 0.9, 0.95]))
        s = E.sens_at_spec(y, p, spec); thr = np.quantile(p[y == 0], spec, method="higher")
        R.check((p[y == 0] <= thr).mean() >= spec - 1e-9, "specificity constraint met")
        R.check(0.0 <= s <= 1.0, "sensitivity in [0, 1]")
        sep = np.where(y == 1, 0.9, 0.1) + rng.random(N) * 0.05
        R.check(E.sens_at_spec(y, sep, 0.95) == 1.0, "separable data -> sensitivity 1")
    R.check(np.isnan(E.sens_at_spec(np.zeros(10, int), np.random.rand(10))), "single-class -> NaN")


def tb_perturb(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        X = rng.standard_normal((6, 400, 12)).astype(np.float32) * rng.uniform(0.2, 3)
        X0 = X.copy(); j = int(rng.integers(0, 12))
        Y = E.perturb(X, "lead_off", j)
        R.check(np.array_equal(X, X0), "input not modified")
        R.check((Y[:, :, j] == 0).all() and np.array_equal(np.delete(Y, j, 2), np.delete(X, j, 2)), "lead_off zeros exactly that lead")
        snr = float(rng.choice([0, 10, 20])); N_ = E.perturb(X, "noise", snr, seed=1)
        got = 10 * np.log10((X ** 2).mean() / ((N_ - X) ** 2).mean())
        R.check(abs(got - snr) < 2.0, "noise SNR near the requested value")
        R.check(np.allclose(E.perturb(X, "noise", 300), X, atol=1e-4) and np.allclose(E.perturb(X, "wander", 0.0), X) and np.allclose(E.perturb(X, "scale", 1.0), X), "zero-level perturbations are identity")
        R.check(np.allclose(E.perturb(X, "scale", 2.0), 2 * X), "scale")
        Wd = E.perturb(X, "wander", 1.0, seed=2)
        R.check(Wd.shape == X.shape and Wd.dtype == np.float32 and np.abs(Wd - X).max() > 0, "wander changes the signal, keeps shape and dtype")
    R.raises(ValueError, E.perturb, np.zeros((1, 10, 12)), "bogus", 1, label="unknown kind")


def tb_reconstruction(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N, T = int(rng.integers(20, 60)), 200
        I, II = rng.standard_normal((N, T)), rng.standard_normal((N, T)) * 1.5 + 0.3 * rng.standard_normal((N, T))
        III, aVR, aVL, aVF = E.derive_limb_leads(I, II)
        X = np.zeros((N, T, 12), np.float32); X[:, :, 0], X[:, :, 1], X[:, :, 2], X[:, :, 3], X[:, :, 4], X[:, :, 5] = I, II, III, aVR, aVL, aVF
        X[:, :, 6:] = rng.standard_normal((N, T, 6)) + 0.5 * I[:, :, None]
        m = E.fit_lead_reconstruction(X, [0, 1]); Xh = E.apply_lead_reconstruction(X, m); r2 = E.reconstruction_r2(X, Xh)
        R.check(np.all(r2[2:6] > 0.999), "derived limb leads are reconstructed exactly from I and II")
        R.check(np.array_equal(Xh[:, :, [0, 1]], X[:, :, [0, 1]]), "measured leads kept exactly")
        R.check(np.all(r2[6:] < 0.9), "independent precordial noise cannot be reconstructed from limb leads")
        R.check(Xh.shape == X.shape and Xh.dtype == np.float32, "shape and dtype")
        m3 = E.fit_lead_reconstruction(X, [0, 1, 6]); r3 = E.reconstruction_r2(X, E.apply_lead_reconstruction(X, m3))
        R.check(r3[7:].mean() >= r2[7:].mean() - 1e-6, "adding a source lead does not hurt")


def tb_shapley(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        p = int(rng.integers(2, 8)); N = 1 << p
        v = rng.standard_normal((N, 3)); v[0] = 0
        phi = E.shapley_from_table(v, p)
        R.check(np.allclose(phi.sum(0), v[N - 1] - v[0]), "efficiency: Shapley values sum to v(all) - v(empty)")
        a = rng.standard_normal(p); va = np.array([sum(a[i] for i in range(p) if (m >> i) & 1) for m in range(N)])
        R.check(np.allclose(E.shapley_from_table(va, p), a), "additive game recovers the weights")
        d = int(rng.integers(0, p)); vd = np.array([sum(a[i] for i in range(p) if (m >> i) & 1 and i != d) for m in range(N)])
        R.check(abs(E.shapley_from_table(vd, p)[d]) < 1e-9, "dummy player gets zero")
        vs = np.array([min(bin(m).count("1"), 2) for m in range(N)], float)
        ps = E.shapley_from_table(vs, p)
        R.check(np.allclose(ps, ps[0]), "symmetric players get equal values")
        vv = rng.random(N); bs = E.best_subset_by_size(vv, p)
        R.check(all(abs(val - max(vv[m] for m in range(N) if bin(m).count("1") == k)) < 1e-12 and bin(mk).count("1") == k for k, mk, val in bs), "best subset per size equals brute force")
        path = E.greedy_forward_from_table(vv, p)
        R.check(len({i for i, _, _ in path}) == p and path[-1][1] == N - 1, "greedy path adds every player once")
        R.check(path[0][2] == max(vv[1 << i] for i in range(p)), "first greedy step is the best single player")
    R.check(E.mask_to_leads(0b101001) == [0, 3, 5], "mask_to_leads")


def tb_saturating(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        a, b, c = rng.uniform(0.7, 0.99), rng.uniform(0.05, 0.4), rng.uniform(0.1, 2.0)
        x = np.array([1, 2, 3, 5, 8, 12.0]); y = a - b * np.exp(-c * x)
        f = E.fit_saturating(x, y)
        R.check(abs(f["a"] - a) < 0.02 and np.allclose(E.saturating_predict(f, x), y, atol=2e-3), "noiseless saturating curve recovered")
        yn = y + rng.normal(0, 0.003, len(x)); fn = E.fit_saturating(x, yn)
        R.check(np.abs(E.saturating_predict(fn, x) - yn).max() < 0.02, "noisy fit stays close")
    R.check(E.fit_saturating([1, 2, 3], [0.5, 0.5, 0.5])["sse"] < 1e-12, "constant data fits exactly")
    f = E.fit_saturating([1, 2, 3, 8], [0.90, 0.97, 0.99, 0.999])
    R.check(f["a"] <= 1.0 + 1e-12, "plateau never exceeds 1")


def tb_bootci(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N = 400; pats = rng.integers(0, 150, N); y = (rng.random((N, 3)) < 0.4).astype(int); p = np.clip(0.5 * y + rng.random((N, 3)) * 0.8, 0, 1)
        m, ci = E.bootstrap_auc_ci(y, p, pats, n_boot=150, seed=1)
        pt = E.macro_auc(y, p)
        R.check(ci[0] <= pt <= ci[1] and ci[0] < ci[1], "CI contains the point estimate")
        R.check(abs(m - pt) < 0.03, "bootstrap mean near the point estimate")
        m2, ci2 = E.bootstrap_auc_ci(np.tile(y, (4, 1)), np.tile(p, (4, 1)), np.tile(pats, 4) + np.repeat(np.arange(4), N) * 1000, n_boot=150, seed=1)
        R.check((ci2[1] - ci2[0]) < (ci[1] - ci[0]) + 0.01, "more patients -> not wider CI")


def tb_softlabels(R, n, seed):
    for s_ in range(n):
        X, meta, scp = E.make_synthetic(n=150, seed=seed + s_)
        db, Y = E.build_labels(meta, scp)
        S = E.build_soft_labels(db, scp)
        R.check(S.shape == Y.shape and ((S > 0).astype(int) == Y.astype(int)).all(), "soft label > 0 exactly where the hard label is 1")
        R.check(S.min() >= 0 and S.max() <= 1 and S[Y == 1].min() >= 0.1 - 1e-6, "soft labels in [floor, 1] for positives")
        T = E.territory_labels(db)
        R.check(set(T) == set(E.MI_TERRITORIES) and all(len(v) == len(db) for v in T.values()), "territory vectors")
        R.check(not (T["anterior"] & (Y[:, 1] == 0)).any() and not (T["inferior"] & (Y[:, 1] == 0)).any(), "territory MI implies the MI superclass")


def tb_redundancy(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        base = pd.DataFrame(rng.normal(size=(300, 8)), columns=["f%d" % i for i in range(8)])
        base["f1"] += 0.6 * base["f0"]                                 # moderately correlated, kept
        df, dups = base.copy(), []
        for j in rng.choice(8, int(rng.integers(1, 4)), replace=False):
            df["dup%d" % j] = df["f%d" % j] + rng.normal(0, 1e-3, 300)
            dups.append(("f%d" % j, "dup%d" % j))
        rel = pd.Series(rng.random(df.shape[1]), index=df.columns)
        kept, dropped = E.drop_correlated(df, rel, 0.95)
        R.check(set(kept) <= set(df.columns), "subset of original")
        c = df[kept].corr(method="spearman").abs().values
        R.check((c[~np.eye(len(kept), dtype=bool)] <= 0.95 + 1e-9).all(), "no kept pair above threshold")
        R.check(all(not (a in kept and b in kept) for a, b in dups), "near-duplicates removed")
        R.check(all((a if rel[a] >= rel[b] else b) in kept for a, b in dups), "more relevant twin survives")
        lin = df.copy()
        lin["combo"] = lin["f2"] + lin["f3"] + rng.normal(0, 0.02, 300)
        keepv, removed = E.vif_prune(lin, 10.0)
        R.check(set(keepv) <= set(lin.columns) and E.vif_values(lin[keepv]).max() <= 10.0 + 1e-6, "VIF <= 10 after pruning")


def tb_bootstrap(R, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        N = 120
        y = (rng.random((N, 5)) < 0.4).astype(int)
        pa = np.clip(y * 0.4 + rng.random((N, 5)) * 0.6, 0, 1)
        pb = rng.random((N, 5))
        pats = rng.integers(0, 90, N)
        r = E.patient_bootstrap(y, pa, pb, pats, n_boot=40, seed=int(rng.integers(0, 10 ** 6)))
        R.check(r["a_ci"][0] <= r["a_ci"][1] and r["diff_ci"][0] <= r["diff_ci"][1], "interval ordering")
        R.check(r["a_ci"][0] - 0.05 <= E.macro_auc(y, pa) <= r["a_ci"][1] + 0.05, "CI close to point estimate")
        R.check(0 < r["p_value"] <= 1 and r["diff_mean"] > 0, "informative model beats noise")


def tb_rpeaks(R, n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(1000) / 100.0
    for _ in range(n):
        hr = rng.uniform(50, 110)
        rr = 60 / hr
        beats = rng.uniform(0.3, rr) + np.arange(0, 10, rr) * (1 + 0.0)
        beats = beats[beats < 9.6]
        sig = sum(np.exp(-0.5 * ((t - b) / 0.012) ** 2) + 0.25 * np.exp(-0.5 * ((t - b - 0.28) / 0.05) ** 2) for b in beats)
        sig = sig + rng.normal(0, 0.02, 1000)
        pk = E.detect_rpeaks(sig)
        truth = np.round(beats * 100).astype(int)
        R.check(abs(len(pk) - len(truth)) <= 1, "beat count")
        R.check(len(pk) > 2 and abs(np.median(np.diff(pk)) - rr * 100) / (rr * 100) < 0.04, "RR interval")
        d = np.abs(pk[:, None] - truth[None, :]).min(axis=1)
        R.check((d <= 3).mean() >= 0.9, "peak positions")


def tb_feature_invariance(R, n, seed):
    rng = np.random.default_rng(seed)
    names = E.feature_names()
    i_hr, i_r, i_bp = names.index("global__hr"), names.index("II__r_amp"), names.index("II__bp_mid")
    for _ in range(n):
        lab = np.array([0, 1, 0, 0, 0]) if rng.random() < 0.5 else np.array([1, 0, 0, 0, 0])
        x = E.bandpass(E.synth_record(lab, rng)[None])[0]
        c = rng.uniform(0.5, 3.0)
        f1, f2 = E.extract_features_record(x), E.extract_features_record(c * x)
        R.check(np.isclose(f1[i_hr], f2[i_hr], equal_nan=True), "heart rate is amplitude-invariant")
        R.check(np.isclose(c * f1[i_r], f2[i_r], rtol=1e-6, equal_nan=True), "R amplitude scales linearly")
        R.check(np.isclose(f1[i_bp], f2[i_bp], rtol=1e-6), "relative band power is scale-invariant")


BLACKBOX = [  # name, function, default number of units, seed
    ("labels vs oracle (records)", tb_labels, 30000, 11),
    ("limb-lead identities and signal rank", tb_limb, 1500, 19),
    ("calibration + balanced accuracy/MCC", tb_calibration, 1000, 20),
    ("weighted AUROC vs sklearn oracle", tb_weighted_auc, 2000, 21),
    ("greedy validation-weighted ensemble", tb_ensemble, 600, 22),
    ("Platt recalibration + entropy", tb_platt, 300, 24),
    ("training-convergence check", tb_converged, 1000, 23),
    ("conformal prediction coverage", tb_conformal, 40, 31),
    ("decision-curve / sens@spec", tb_utility, 400, 32),
    ("robustness perturbations", tb_perturb, 200, 33),
    ("lead reconstruction", tb_reconstruction, 60, 34),
    ("Shapley / subset selection", tb_shapley, 250, 35),
    ("saturating curve", tb_saturating, 200, 36),
    ("single-model bootstrap CI", tb_bootci, 20, 37),
    ("soft labels + MI territories", tb_softlabels, 12, 38),
    ("lead selection", tb_select_leads, 6000, 12),
    ("lead selection errors", tb_select_leads_errors, 500, 13),
    ("band-pass filter properties", tb_bandpass, 5000, 14),
    ("AUROC vs oracle + invariances", tb_metrics, 4000, 15),
    ("Holm correction", tb_holm, 8000, 16),
    ("fit-status rules", tb_fit_status, 2000, 17),
    ("one-SE rule for k", tb_choose_k, 3000, 18),
    ("multi-label metrics", tb_multilabel, 1200, 19),
    ("z-score (train-only stats)", tb_zscore, 3000, 20),
    ("redundancy filters (corr, VIF)", tb_redundancy, 300, 21),
    ("patient bootstrap", tb_bootstrap, 40, 22),
    ("R-peak detector", tb_rpeaks, 1000, 23),
    ("feature invariances", tb_feature_invariance, 300, 24),
]


def run_blackbox(scale=1.0, verbose=True):
    rows = []
    for name, fn, n, seed in BLACKBOX:
        R, t0 = Runner(), time.time()
        try:
            fn(R, max(int(n * scale), 1), seed)
        except Exception:                      # a crash is a failure, and we show where it happened
            import traceback
            R.fails.append("CRASH in %s:\n%s" % (name, traceback.format_exc()))
            print("  !! %s crashed:\n%s" % (name, traceback.format_exc()))
        rows.append({"suite": "black-box", "test": name, "cases": R.cases, "failures": len(R.fails),
                     "seconds": round(time.time() - t0, 1), "first_failure": (R.fails[0] if R.fails else "")})
        if verbose:
            print("  %-34s %7d cases  %d failed  %5.1fs" % (name, R.cases, len(R.fails), rows[-1]["seconds"]))
    return pd.DataFrame(rows)


# ============================ WHITE-BOX TESTS ================================
def _synthetic_small(n=300, seed=5):
    X, meta, scp = E.make_synthetic(n=n, seed=seed)
    db, Y = E.build_labels(meta, scp)
    meta = meta.loc[db.index]
    X = X[meta.index.values - 1]
    return X, meta, Y


def run_whitebox_cases():
    """Targets every branch of ecglib explicitly. Returns Runner."""
    R = Runner()
    # parse_scp_codes
    R.check(E.parse_scp_codes({"A": 1.0}) == {"A": 1.0}, "dict passthrough")
    R.check(E.parse_scp_codes(float("nan")) == {} and E.parse_scp_codes(None) == {}, "missing value")
    R.check(E.parse_scp_codes("{'NORM': 100.0}") == {"NORM": 100.0}, "string dict")
    R.raises(ValueError, E.parse_scp_codes, "[1, 2]", label="non-dict literal")
    # code_to_superclass_map
    scp = pd.DataFrame([("A", 1, "MI"), ("B", 0, "MI"), ("C", 1, None), ("D", 1, "OTHER")],
                       columns=["code", "diagnostic", "diagnostic_class"]).set_index("code")
    R.check(E.code_to_superclass_map(scp) == {"A": "MI"}, "only diagnostic, known classes")
    # build_labels incl. empty frame
    out, Y = E.build_labels(pd.DataFrame({"scp_codes": []}), scp)
    R.check(len(out) == 0 and Y.shape == (0, 5), "empty input")
    # bandpass errors
    for lo, hi in ((0, 40), (10, 5), (1, 60), (-1, 10)):
        R.raises(ValueError, E.bandpass, np.zeros((1, 1000, 1)), 100, lo, hi, label="cutoffs %s-%s" % (lo, hi))
    # lead_indices
    R.check(E.lead_indices(6) == [0, 1, 2, 3, 4, 5] and E.lead_indices(["II"]) == [1], "lead sets")
    R.check(E.lead_indices(np.int64(1)) == [1], "numpy integer lead set")
    # zscore constant lead
    m, s = E.fit_zscore(np.ones((4, 10, 12), dtype=np.float32))
    R.check((s == 1.0).all(), "constant lead std replaced by 1")
    # detect_rpeaks edge branches
    R.check(len(E.detect_rpeaks(np.zeros(1000))) == 0, "flat signal")
    R.check(len(E.detect_rpeaks(np.arange(50.0))) == 0, "too short")
    # beat template without usable beats
    tm, nb = E.beat_template(np.zeros(100), np.array([3, 98]))
    R.check(nb == 0 and (tm == 0).all(), "edge peaks ignored")
    R.check(np.isnan(E._qrs_width(np.zeros(60))), "qrs width of empty template")
    # extract_features_record branches
    R.raises(ValueError, E.extract_features_record, np.zeros((1000, 5)), label="wrong shape")
    R.raises(ValueError, E.extract_features_record, np.zeros(1000), label="1-D")
    flat = np.zeros((1000, 12))
    f = E.extract_features_record(flat)
    R.check(np.isnan(f[E.feature_names().index("global__hr")]), "no beats -> NaN heart rate")
    X, meta, Y2 = _synthetic_small(40, 3)
    Xf = E.bandpass(X)
    a, b = E.extract_features(Xf[:20], n_jobs=1, batch=7), E.extract_features(Xf[:20], n_jobs=2, batch=7)
    R.check(a.shape == (20, len(E.feature_names())) and np.allclose(a.values, b.values, equal_nan=True),
            "sequential == parallel")
    R.check(E.columns_for_leads(list(a.columns), 1)[-1].startswith("global__")
            and len(E.columns_for_leads(list(a.columns), ["I", "II"])) == 2 * len(E.PER_LEAD_FEATURES) + len(E.GLOBAL_FEATURES),
            "columns_for_leads")
    # feature selection helpers
    df = pd.DataFrame({"c": np.ones(20), "x": np.arange(20.0), "y": np.arange(20.0) * 2 + 0.0})
    keep, drop = E.drop_low_variance(df)
    R.check(keep == ["x", "y"] and drop == ["c"], "low-variance drop")
    R.check(len(E.vif_prune(df[["x"]], 10)[0]) == 1, "single column stays")
    kept, removed = E.vif_prune(df[["x", "y"]], 10, max_iter=5)
    R.check(len(kept) == 1 and removed, "perfect collinearity pruned")
    R.check(E.choose_k_one_se([5, 10, 20], [0.8, 0.9, 0.9], [0.0, 0.0, 0.0]) == 10, "tie -> smaller k")
    # metrics
    y = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 1, 1, 0, 0], [1, 0, 0, 1, 1]] * 3)
    p = np.clip(y * 0.6 + np.random.default_rng(0).random(y.shape) * 0.4, 0, 1)
    R.check(len(E.per_class_auc(y, p)) == 5 and 0 <= E.macro_ap(y, p) <= 1, "per-class AUROC / AUPRC")
    R.check(len(E.best_thresholds(y, p)) == 5 and len(E.best_thresholds(y, p, np.array([0.3, 0.5]))) == 5, "thresholds")
    # bootstrap with a very rare class (retry branch)
    yr = (np.random.default_rng(1).random((60, 5)) < 0.5).astype(int)
    yr[:, 4] = 0
    yr[0, 4] = 1
    r = E.patient_bootstrap(yr, p[:1].repeat(60, 0) * 0 + np.random.default_rng(2).random((60, 5)),
                            np.random.default_rng(3).random((60, 5)), np.arange(60), n_boot=5, seed=0)
    R.check(r["n_boot"] <= 5, "rare-class retry branch terminates")
    # fit_status branches
    R.check(E.fit_status(0.6, 0.6) == "UNDERFIT" and E.fit_status(0.99, 0.8) == "OVERFIT" and E.fit_status(0.9, 0.88) == "OK",
            "three fit states")
    # audits
    Xa = np.random.default_rng(0).normal(0, 1, (6, 100, 12)).astype(np.float32)
    Xa[1] = Xa[0]
    Xa[2, :, 4] = 0.0
    Xa[3, 5, 5] = np.nan
    Xa[4, 7, 7] = np.inf
    Xa[5, 0, 0] = 99.0
    au = E.audit_signals(Xa)
    R.check(au["duplicate_records"] == 1 and au["records_with_flat_lead"] >= 1 and au["n_nan"] == 1
            and au["n_inf"] == 1 and au["records_extreme_amplitude"] >= 1, "signal audit finds injected defects")
    mt = pd.DataFrame({"patient_id": [1, 1, 2], "strat_fold": [1, 2, 3]})
    sp = E.audit_split(mt, np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 0, 0, 0]]))
    R.check(sp["patients_in_multiple_folds"] == 1, "split audit finds patient leakage")
    fa = E.audit_features(pd.DataFrame({"a": [1, np.nan, 3.0], "b": [1, 1, 1.0]}))
    R.check(fa["nan_cells"] == 1 and fa["constant_features"] == 1, "feature audit")
    # synthetic generator reproducibility and options
    X1, m1, _ = E.make_synthetic(n=30, seed=9)
    X2, m2, _ = E.make_synthetic(n=30, seed=9)
    R.check(np.array_equal(X1, X2) and m1.equals(m2), "generator is deterministic")
    X3, _, _ = E.make_synthetic(n=60, seed=9, flat_lead_rate=1.0)
    R.check(E.audit_signals(X3)["records_with_flat_lead"] == 60, "flat-lead injection works")
    # imputation / relevance / selection chain
    Fi = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [np.nan] * 4})
    Fm, med = E.impute_median(Fi)
    R.check(not Fm.isna().any().any() and med["a"] == 3.0, "median imputation")
    # selection chain + mini pipeline on a small synthetic set (covers pipeline helpers)
    Xp, mp, Yp = _synthetic_small(160, 6)
    Fp = E.extract_features(E.bandpass(Xp), n_jobs=1)
    rp = E.run_mini_pipeline(Fp, Yp, mp["strat_fold"].values, leads=3, seed=0, max_features=10)
    R.check(len(rp["columns"]) <= 10 and rp["p_test"].shape[1] == 5, "mini pipeline output")
    # deep models (only when torch exists)
    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False
    if have_torch:
        for nl in (12, 6, 3, 2, 1):
            for maker in (E.make_resnet1d, E.make_cnn1d):
                net = maker(nl)
                out = net(torch.zeros(4, nl, 1000))
                R.check(tuple(out.shape) == (4, 5), "forward shape %s %d leads" % (maker.__name__, nl))
        R.check(0.8e6 < E.count_parameters(E.make_resnet1d(12)) < 1.2e6, "ResNet1D ~1M parameters")
        R.check(1.0e5 < E.count_parameters(E.make_cnn1d(12)) < 3.0e5, "CNN ~0.2M parameters")
        R.check(E.predict_deep(E.make_cnn1d(3), np.zeros((0, 1000, 3), dtype=np.float32)).shape == (0, 5), "empty batch")
        Xs, ms, Ys = _synthetic_small(120, 4)
        Xn = E.apply_zscore(E.bandpass(Xs), *E.fit_zscore(E.bandpass(Xs)))[:, :, [1]]
        net, h = E.train_deep(E.make_cnn1d(1), Xn[:80], Ys[:80], Xn[80:], Ys[80:], epochs=2, batch=32, verbose=False)
        R.check(len(h["val_auroc"]) >= 1 and "best_epoch" in h, "training loop runs")
        net2, h2 = E.train_deep(E.make_cnn1d(1), Xn[:80], Ys[:80], Xn[80:], Ys[80:], epochs=2, batch=32, verbose=False,
                                mask_fn=lambda xb: xb * 0.5)
        R.check(len(h2["val_auroc"]) >= 1, "training loop with mask hook runs")
        net3, h3 = E.train_deep(E.make_cnn1d(1), Xn[:80], Ys[:80], Xn[80:], Ys[80:], epochs=2, batch=32, verbose=False,
                                soft=0.5 * Ys[:80] + 0.25)
        R.check(len(h3["val_auroc"]) >= 1, "training loop with soft (distillation) targets runs")
        import torch
        # extra_loss hook: an L1 penalty on the first convolution must shrink its weights
        _, ha = E.train_deep(E.make_cnn1d(1, widths=(8, 8)), Xn[:80], Ys[:80], Xn[80:], Ys[80:], epochs=2, batch=32, verbose=False, seed=3)
        _, hb = E.train_deep(E.make_cnn1d(1, widths=(8, 8)), Xn[:80], Ys[:80], Xn[80:], Ys[80:], epochs=2, batch=32, verbose=False, seed=3,
                             extra_loss=lambda m: 10.0 + 0.0 * m[0].weight.abs().mean())
        R.check(abs((hb["train_loss"][0] - ha["train_loss"][0]) - 10.0) < 0.5, "extra_loss term is added to the training loss")
        # gated CNN
        gnet = E.make_gated_cnn1d(4, widths=(8, 8)); g = gnet.gates()
        R.check(abs(float(g.max().detach()) - 1.0) < 1e-6 and 0.0 <= float(gnet.penalty().detach()) <= 1.0 + 1e-6, "gates normalised to max 1, penalty in [0, 1]")
        R.check(abs(float(gnet.penalty().detach()) - 1.0) < 1e-6, "equal gates -> penalty 1")
        with torch.no_grad():
            gnet.logits.copy_(torch.tensor([8.0, -8.0, -8.0, -8.0]))
        R.check(float(gnet.penalty().detach()) < 0.01, "one open lead -> penalty near 0")
        gnet.logits.requires_grad_(True); gnet(torch.zeros(2, 4, 1000)).sum().backward()
        R.check(gnet.logits.grad is not None and tuple(gnet(torch.zeros(2, 4, 1000)).shape) == (2, 5), "gated CNN forward and gradient")
        # random lead masks
        fn = E.make_random_lead_mask(12, min_keep=1, p_full=0.3, seed=1)
        xb = torch.ones(400, 12, 50); mb = fn(xb); kept = (mb[:, :, 0] > 0)
        R.check(bool((kept.sum(1) >= 1).all()) and bool((kept.sum(1) == 12).float().mean() > 0.2) and bool((kept.sum(1) < 12).any()), "random mask keeps >= 1 lead and varies")
        R.check(bool((xb == 1).all()), "mask does not modify its input")
        # masked prediction
        pm = E.predict_masked_many(net, Xn[:10], [np.ones(1, bool), np.zeros(1, bool)])
        R.check(pm.shape == (2, 10, 5), "predict_masked_many shape")
        # NT-Xent
        z = torch.randn(16, 8); zz = torch.randn(16, 8)
        la, lr_ = float(E.nt_xent_loss(z, z + 0.01 * torch.randn(16, 8))), float(E.nt_xent_loss(z, zz))
        R.check(la < lr_ and np.isfinite(la) and la >= 0, "aligned pairs have lower NT-Xent than random pairs")
        R.check(abs(float(E.nt_xent_loss(z, zz)) - float(E.nt_xent_loss(zz, z))) < 1e-5 and abs(float(E.nt_xent_loss(3 * z, zz)) - lr_) < 1e-4, "NT-Xent symmetric and scale-invariant")
        # depthwise-separable CNN and MAC counter
        ds, st = E.make_dscnn1d(3), E.make_cnn1d(3)
        R.check(tuple(ds(torch.zeros(2, 3, 1000)).shape) == (2, 5) and E.count_parameters(ds) < E.count_parameters(st) / 5, "DS-CNN is much smaller than the CNN")
        R.check(E.count_macs(ds, 3) < E.count_macs(st, 3), "DS-CNN has fewer multiply-adds")
        R.check(E.count_macs(torch.nn.Conv1d(2, 3, 5, padding=2), 2, 100) == 100 * 3 * 2 * 5, "MAC count of one convolution")
        R.check(E.count_macs(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(200, 7)), 2, 100) == 200 * 7, "MAC count of one linear layer")
    return R


def run_whitebox_with_coverage(min_cov=85.0):
    """Run white-box cases plus a small black-box sample under coverage.py (branch coverage)."""
    import coverage
    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False
    cov = coverage.Coverage(branch=True, include=["*ecglib.py"], data_file=None)
    if not have_torch:                       # deep-learning functions cannot run without torch
        for fn in ("make_resnet1d", "make_cnn1d", "count_parameters", "train_deep", "predict_deep"):
            cov.exclude(r"def %s\(" % fn)
    cov.start()
    importlib.reload(E)                      # so that module-level lines are measured too
    R = run_whitebox_cases()
    for name, fn, n, seed in BLACKBOX:       # light black-box pass to exercise normal paths
        fn(R, max(n // 100, 1), seed)
    cov.stop()
    buf = io.StringIO()
    total = cov.report(file=buf, show_missing=True)
    path = [f for f in cov.get_data().measured_files() if f.endswith("ecglib.py")][0]
    _, stmts, excluded, missing, _ = cov.analysis2(path)
    return {"cases": R.cases, "failures": R.fails, "coverage_percent": float(total),
            "statements": len(stmts), "missing_lines": missing, "torch": have_torch,
            "report": buf.getvalue(), "meets_threshold": total >= min_cov}


# ============================ INTEGRATION TESTS ==============================
def run_integration(verbose=True):
    rows, F_cache = [], {}
    X, meta, Y = _synthetic_small(500, 7)
    folds = meta["strat_fold"].values
    Xf = E.bandpass(X)

    def timed(name, fn):
        R, t0 = Runner(), time.time()
        fn(R)
        rows.append({"suite": "integration", "test": name, "cases": R.cases, "failures": len(R.fails),
                     "seconds": round(time.time() - t0, 1), "first_failure": R.fails[0] if R.fails else ""})
        if verbose:
            print("  %-46s %5d cases  %d failed  %5.1fs" % (name, R.cases, len(R.fails), rows[-1]["seconds"]))

    F = E.extract_features(Xf, n_jobs=1)

    def t_pipeline(R):
        R.check(Xf.shape == X.shape and np.isfinite(Xf).all(), "filtered signals finite")
        R.check(F.shape == (len(X), len(E.feature_names())), "feature table shape")
        for L in (12, 6, 3, 2, 1):
            r = E.run_mini_pipeline(F, Y, folds, leads=L, seed=0)
            R.check(r["p_val"].shape[1] == 5 and r["p_test"].shape[1] == 5, "5 outputs")
            R.check(np.isfinite(r["p_test"]).all() and (r["p_test"] >= 0).all() and (r["p_test"] <= 1).all(), "probabilities valid")
            R.check(len(r["columns"]) == len(set(r["columns"])) and len(r["columns"]) > 0, "no duplicate selected features")
            R.check(all(c in E.columns_for_leads(list(F.columns), L) for c in r["columns"]), "only features from available leads")
            R.check(r["test_auroc"] > 0.55, "model learns something on every lead set")
        a = E.run_mini_pipeline(F, Y, folds, leads=3, seed=1)
        b = E.run_mini_pipeline(F, Y, folds, leads=3, seed=1)
        R.check(np.allclose(a["p_test"], b["p_test"]) and a["columns"] == b["columns"], "deterministic for equal seeds")

    def t_leakage(R):
        base = E.run_mini_pipeline(F, Y, folds, leads=12, seed=0)
        te = folds == 10
        F2 = F.copy()
        F2.loc[te, :] = F2.loc[te, :].values * 7.0 + 3.0                  # destroy the test fold
        r2 = E.run_mini_pipeline(F2, Y, folds, leads=12, seed=0)
        R.check(r2["columns"] == base["columns"], "selection must not see the test fold")
        R.check(np.allclose(r2["mean"], base["mean"]) and np.allclose(r2["std"], base["std"]), "scaler must not see the test fold")
        R.check(np.allclose(r2["medians"].values, base["medians"].values, equal_nan=True), "imputer must not see the test fold")
        R.check(np.allclose(r2["thr"], base["thr"]), "thresholds come from validation only")
        Y2 = Y.copy()
        Y2[te] = Y2[te][np.random.default_rng(0).permutation(te.sum())]    # scramble test labels
        r3 = E.run_mini_pipeline(F, Y2, folds, leads=12, seed=0)
        R.check(r3["columns"] == base["columns"] and np.allclose(r3["p_test"], base["p_test"]), "test labels never used for fitting")
        R.check(meta.groupby("patient_id")["strat_fold"].nunique().max() == 1, "patients never cross folds")
        Ys = Y.copy()
        tr = folds <= 8
        Ys[tr] = Ys[tr][np.random.default_rng(1).permutation(tr.sum())]    # canary: shuffled training labels
        rs = E.run_mini_pipeline(F, Ys, folds, leads=12, seed=0)
        R.check(0.35 <= rs["test_auroc"] <= 0.65, "shuffled-label canary stays near chance (no leakage)")

    def t_lead_consistency(R):
        rng = np.random.default_rng(0)
        names = E.feature_names()
        for i in range(25):
            x = Xf[i].copy()
            for L in (6, 3, 2, 1):
                keep = E.lead_indices(L)
                y = x.copy()
                other = [j for j in range(12) if j not in keep]
                y[:, other] = rng.normal(0, 5, (1000, len(other)))        # replace unavailable leads by noise
                cols = [names.index(c) for c in E.columns_for_leads(names, L)]
                fa, fb = E.extract_features_record(x), E.extract_features_record(y)
                R.check(np.allclose(fa[cols], fb[cols], equal_nan=True), "features depend only on available leads")

    def t_metrics_flow(R):
        r = E.run_mini_pipeline(F, Y, folds, leads=12, seed=0)
        te = folds == 10
        m = E.multilabel_metrics(Y[te], r["p_test"], r["thr"])
        R.check(abs(m["macro_auroc"] - r["test_auroc"]) < 1e-12, "metrics agree with pipeline")
        R.check(m["label_accuracy"] > 0.5 and m["hamming_loss"] < 0.5, "accuracy better than coin flip")
        prior = np.tile(Y[folds <= 8].mean(axis=0), (te.sum(), 1))
        R.check(m["brier"] <= E.multilabel_metrics(Y[te], prior, np.full(5, 0.5))["brier"] + 1e-9,
                "model Brier score at least as good as the prior")

    timed("pipeline end-to-end (5 lead sets) + determinism", t_pipeline)
    timed("leakage tests + shuffled-label canary", t_leakage)
    timed("features depend only on available leads", t_lead_consistency)
    timed("metrics flow and sanity vs prior baseline", t_metrics_flow)
    return pd.DataFrame(rows)


# ============================ MUTATION TESTING ===============================
def run_mutation(verbose=True):
    """Inject known bugs into ecglib and check that the suite notices each one."""
    from scipy.signal import butter, lfilter
    orig = {k: getattr(E, k) for k in ("select_leads", "fit_zscore", "code_to_superclass_map", "holm",
                                       "multilabel_metrics", "bandpass", "choose_k_one_se", "fit_status",
                                       "macro_auc", "drop_correlated")}

    def m_select(X, leads):
        return orig["select_leads"](X, leads)[:, :, ::-1]

    def m_zscore(X):
        m, s = orig["fit_zscore"](X)
        return m, np.ones_like(s)

    def m_map(scp):
        d = orig["code_to_superclass_map"](scp)
        return {k: v for k, v in d.items() if v != "HYP"}

    def m_holm(p):
        p = np.asarray(p, float)
        return np.minimum(p * len(p), 1.0)

    def m_ml(y, p, thr):
        r = orig["multilabel_metrics"](y, p, thr)
        r["hamming_loss"] = 1 - r["hamming_loss"] + 0.1
        return r

    def m_bp(X, fs=100, lo=0.5, hi=40.0, order=4):
        sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
        from scipy.signal import sosfilt
        return sosfilt(sos, X, axis=1).astype(np.float32)           # forward only: phase shift

    def m_k(ks, means, ses):
        return int(np.asarray(ks)[int(np.argmax(means))])

    def m_fit(tr, va, under_thresh=0.8, gap_tol=0.05):
        return "OVERFIT" if tr - va > gap_tol else "OK"

    def m_auc(y, p):
        return float(E.per_class_auc(y, p).max())

    def m_corr(df, relevance, thresh=0.95):
        return list(df.columns), {}

    mutants = [
        ("select_leads returns leads in reverse order", "select_leads", m_select, tb_select_leads, 50),
        ("fit_zscore forgets to scale by std", "fit_zscore", m_zscore, tb_zscore, 20),
        ("label map ignores the HYP superclass", "code_to_superclass_map", m_map, tb_labels, 1000),
        ("Holm without monotone step-up", "holm", m_holm, tb_holm, 300),
        ("hamming loss computed wrongly", "multilabel_metrics", m_ml, tb_multilabel, 20),
        ("band-pass is forward-only (phase shift)", "bandpass", m_bp, tb_bandpass, 20),
        ("one-SE rule replaced by arg-max", "choose_k_one_se", m_k, tb_choose_k, 200),
        ("fit status never reports UNDERFIT", "fit_status", m_fit, tb_fit_status, 200),
        ("macro AUROC uses max instead of mean", "macro_auc", m_auc, tb_metrics, 20),
        ("redundancy filter keeps everything", "drop_correlated", m_corr, tb_redundancy, 5),
    ]
    rows = []
    for desc, target, mutant, test, n in mutants:
        R = Runner()
        setattr(E, target, mutant)
        try:
            test(R, n, 99)
        finally:
            setattr(E, target, orig[target])
        rows.append({"injected bug": desc, "failed checks": len(R.fails), "detected": len(R.fails) > 0})
        if verbose:
            print("  %-48s -> %s (%d failing checks)" % (desc, "KILLED" if R.fails else "SURVIVED", len(R.fails)))
    # the original code must still pass the same checks
    clean = Runner()
    for _, _, _, test, n in mutants:
        test(clean, max(n // 4, 1), 99)
    return pd.DataFrame(rows), len(clean.fails)
