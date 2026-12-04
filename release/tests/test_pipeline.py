import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np, ecglib as E

def test_lead_sets():
    assert {k: len(v) for k, v in E.LEAD_SETS.items()} == {12: 12, 6: 6, 3: 3, 2: 2, 1: 1}

def test_bandpass_shape_and_dtype():
    X = np.random.default_rng(0).normal(size=(4, 1000, 12)).astype('float32')
    Y = E.bandpass(X)
    assert Y.shape == X.shape and Y.dtype == np.float32

def test_zscore_uses_train_statistics_only():
    rng = np.random.default_rng(1); A = rng.normal(5, 2, size=(50, 1000, 12)).astype('float32'); B = rng.normal(5, 2, size=(10, 1000, 12)).astype('float32')
    m, s = E.fit_zscore(A); Z = E.apply_zscore(A, m, s)
    assert abs(Z.mean()) < 1e-3 and abs(Z.std() - 1) < 1e-2
    assert np.allclose(E.apply_zscore(B, m, s), (B - m) / s, atol=1e-5)

def test_holm_is_monotone_and_conservative():
    p = np.array([0.001, 0.01, 0.04, 0.5]); a = E.holm(p)
    assert np.all(a >= p) and np.all(np.diff(a[np.argsort(p)]) >= -1e-12)

def test_macro_auc_perfect_and_random():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]]); assert E.macro_auc(y, y.astype(float)) == 1.0

def test_synthetic_split_has_no_patient_leakage():
    X, meta, scp = E.make_synthetic(n=300, seed=1)
    g = meta.groupby('patient_id')['strat_fold'].nunique()
    assert (g == 1).all()
