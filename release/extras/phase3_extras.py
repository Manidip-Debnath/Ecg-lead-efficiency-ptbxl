"""Extra analyses for Phase 3 (run AFTER the main notebook, on the machine that has PTB-XL).

    python extras/phase3_extras.py --data /path/to/ptb-xl-1.0.3 --out extras_out
    python extras/phase3_extras.py --selftest            # tiny synthetic run that only checks the code paths

What it does (each step writes a CSV; figures go to PDF; one summary file collects everything):
  A  AUROC and AUPRC for LogReg, RF, XGBoost, MLP, CNN and ResNet at 12/6/3/2/1 leads
  B  per-class AUROC drop from 12 to 1 lead for feature models vs the CNN (why H2 reversed)
  C  subgroup AUROC (sex, age band) at 12, 3 and 1 lead
  D  calibration at 1 and 12 leads (ECE before/after Platt, reliability plot)
  E  conformal prediction sets (how often the model abstains) at 1 and 12 leads
  F  single-lead sweep (II, I, V1, V5) with 3 seeds
  G  greedy forward lead selection with the CNN (k = 1..3)
  H  robustness: one lead switched off, lower sampling rate (50 and 25 Hz)
  I  weight quantisation (fp16 and int8, simulated) : size and AUROC
  J  CPU latency per record
Trained weights are read from release/models (written by notebook cell 89). Hyper-parameters of the feature models are the
ones reported in the paper, so the AUROC column is printed next to the paper's value as a sanity check.
"""
import argparse, json, os, sys, time, pathlib, tempfile
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import ecglib as E

ap = argparse.ArgumentParser()
ap.add_argument("--data", help="PTB-XL root folder (contains ptbxl_database.csv)")
ap.add_argument("--cache", help="optional .npy with the 100 Hz signals in the order of the labelled records")
ap.add_argument("--release", default=str(HERE.parent), help="release folder holding models/ and reports/")
ap.add_argument("--out", default="extras_out")
ap.add_argument("--epochs", type=int, default=40, help="epochs for steps F and G")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--only", default="", help="comma list of step letters, e.g. A,B,D")
ap.add_argument("--skip", default="", help="comma list of step letters to skip, e.g. G")
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
OUT = pathlib.Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
SEL = set(args.only.upper().split(",")) - {""} or set("ABCDEFGHIJ"); SEL -= set(args.skip.upper().split(","))

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    E.TRAIN_DEFAULTS.update(batch=128, gpu_resident=True)
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

# ------------------------------------------------------------------ data
SELF_TMP = None
if args.selftest:
    SELF_TMP = pathlib.Path(tempfile.mkdtemp(prefix="p3x_"))
    Xs, meta_full, scp = E.make_synthetic(500, seed=1)
    meta, Y = E.build_labels(meta_full, scp); X_raw = Xs[meta.index.values - 1]
    args.epochs, args.seeds, args.boot = 1, 2, 50
else:
    root = pathlib.Path(args.data)
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id"); scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    meta, Y = E.build_labels(db, scp)
    import wfdb, joblib
    cache = pathlib.Path(args.cache) if args.cache else None
    if cache is None:
        for c in list(pathlib.Path(".").glob("cache/ptbxl_100hz_*.npy")) + list(HERE.parent.glob("../cache/ptbxl_100hz_*.npy")):
            if str(len(meta)) in c.name: cache = c; break
    if cache is not None and cache.exists():
        X_raw = np.load(cache); say("signals from cache", cache)
    else:
        rd = lambda f: wfdb.rdsamp(str(root / f))[0].astype(np.float32)
        X_raw = np.stack(joblib.Parallel(n_jobs=-1, prefer="threads")(joblib.delayed(rd)(f) for f in meta["filename_lr"]))
assert len(X_raw) == len(meta) == len(Y)
folds, patients = meta["strat_fold"].values.astype(int), meta["patient_id"].values
tr, va, te = folds <= 8, folds == 9, folds == 10
Xf = E.bandpass(X_raw); zmean, zstd = E.fit_zscore(Xf[tr]); y_va, y_te, pats_te = Y[va], Y[te], patients[te]
say(f"records {len(Y):,} | train {tr.sum():,} val {va.sum():,} test {te.sum():,} | device {DEVICE}")

REL = pathlib.Path(args.release)
if args.selftest:                                   # random weights, only to exercise the code
    REL = SELF_TMP / "release"; (REL / "models").mkdir(parents=True); (REL / "reports").mkdir()
    W = (32, 64, 128, 128)
    for L in (12, 6, 3, 2, 1): torch.save(E.make_cnn1d(L, widths=W).state_dict(), REL / "models" / f"cnn1d_{L}leads.pt")
    torch.save(E.make_resnet1d(12, widths=W).state_dict(), REL / "models" / "resnet1d_12leads.pt")
    json.dump(dict(widths=list(W)), open(REL / "models" / "meta.json", "w"))
    cols = E.feature_names(); json.dump(dict(selected_features={str(L): E.columns_for_leads(cols, L)[:25] for L in (12, 6, 3, 2, 1)}), open(REL / "reports" / "run_manifest.json", "w"))
    pd.DataFrame(dict(model=[], leads=[], test_macro_auroc=[])).to_csv(REL / "reports" / "results_lead_reduction.csv", index=False)
META = json.load(open(REL / "models" / "meta.json")); WIDTHS = tuple(META["widths"])
MANIFEST = json.load(open(REL / "reports" / "run_manifest.json"))
PAPER = pd.read_csv(REL / "reports" / "results_lead_reduction.csv")
LEADSETS = (12, 6, 3, 2, 1)

def zin(mask, L=None, names=None, X=None):
    idx = E.lead_indices(names if names is not None else L)
    return E.apply_zscore((Xf if X is None else X)[mask][:, :, idx], zmean[idx], zstd[idx])
def load_net(kind, L):
    net = (E.make_resnet1d if kind == "ResNet1D" else E.make_cnn1d)(L, widths=WIDTHS)
    net.load_state_dict(torch.load(REL / "models" / (f"cnn1d_{L}leads.pt" if kind == "CNN1D" else f"resnet1d_{L}leads.pt"), map_location="cpu")); return net.eval()
NETS = {("CNN1D", L): load_net("CNN1D", L) for L in LEADSETS}; NETS[("ResNet1D", 12)] = load_net("ResNet1D", 12)
P = {}                                              # (model, L) -> dict(val, test)
for (k, L), net in NETS.items():
    net_d = net.to(DEVICE)
    P[(k, L)] = dict(val=E.predict_deep(net_d, zin(va, L), DEVICE), test=E.predict_deep(net_d, zin(te, L), DEVICE)); net.cpu()
def paper_auc(model, L):
    r = PAPER[(PAPER.model.str.startswith(model)) & (PAPER.leads == L)]
    return float(r.test_macro_auroc.iloc[0]) if len(r) else np.nan
def done(step, t0): say(f"[{step}] done in {time.time() - t0:.0f}s")

# ------------------------------------------------------------------ A, B  feature models + AUROC/AUPRC
FEAT = {}
if SEL & set("AB"):
    t0 = time.time()
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.multiclass import OneVsRestClassifier
    from xgboost import XGBClassifier
    F = E.extract_features(Xf, n_jobs=-1); Fimp, med = E.impute_median(F[tr].reset_index(drop=True)); Fall = F.reset_index(drop=True).fillna(med).fillna(0.0)
    seed = 42
    FACT = {"LogReg": lambda: make_pipeline(StandardScaler(), OneVsRestClassifier(LogisticRegression(C=0.05, max_iter=3000))),
            "RandomForest": lambda: OneVsRestClassifier(RandomForestClassifier(400, max_depth=18, n_jobs=-1, random_state=seed)),
            "XGBoost": lambda: OneVsRestClassifier(XGBClassifier(n_estimators=100, max_depth=4, n_jobs=-1, random_state=seed, tree_method="hist")),
            "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=1.0, max_iter=300, random_state=seed))}
    for L in LEADSETS:
        cols = [c for c in MANIFEST["selected_features"][str(L)] if c in Fall.columns]
        for name, mk in FACT.items():
            m = mk().fit(Fall.loc[tr, cols].values, Y[tr]); FEAT[(name, L)] = dict(val=m.predict_proba(Fall.loc[va, cols].values), test=m.predict_proba(Fall.loc[te, cols].values))
        say(f"   features fitted for {L} leads ({len(cols)} columns)")
    done("A-features", t0)
ALLP = {**FEAT, **{("CNN1D (seed 0)" if k == "CNN1D" else k, L): v for (k, L), v in P.items()}}
if "A" in SEL:
    rows = []
    for (name, L), v in ALLP.items():
        rows.append(dict(model=name, leads=L, auroc=E.macro_auc(y_te, v["test"]), auprc=E.macro_ap(y_te, v["test"]), paper_auroc=paper_auc(name.split(" (")[0].replace("LogReg", "LogReg"), L)))
    A = pd.DataFrame(rows).sort_values(["model", "leads"], ascending=[True, False]); A.to_csv(OUT / "A_auroc_auprc.csv", index=False)
    say("\n[A] macro AUROC / AUPRC on the test fold\n" + A.round(3).to_string(index=False))
    pv = A.pivot(index="model", columns="leads", values="auprc")[list(LEADSETS)]; say("\n[A] AUPRC table (rows = models, columns = lead count)\n" + pv.round(3).to_string())
if "B" in SEL:
    rows = []
    for name in sorted({k for k, _ in ALLP}):
        if (name, 12) in ALLP and (name, 1) in ALLP:
            a, b = np.array(E.per_class_auc(y_te, ALLP[(name, 12)]["test"])), np.array(E.per_class_auc(y_te, ALLP[(name, 1)]["test"]))
            rows.append(dict(model=name, **{f"{c} drop": a[i] - b[i] for i, c in enumerate(E.SUPERCLASSES)}, mean_drop=float((a - b).mean())))
    B = pd.DataFrame(rows); B.to_csv(OUT / "B_per_class_drop_12_to_1.csv", index=False); say("\n[B] per-class AUROC lost going from 12 leads to lead II alone\n" + B.round(3).to_string(index=False))

# ------------------------------------------------------------------ C subgroups
if "C" in SEL:
    t0 = time.time(); mt = meta.iloc[np.flatnonzero(te)].copy(); mt["age_band"] = pd.cut(mt["age"], [0, 40, 60, 75, 120], labels=["<40", "40-59", "60-74", "75+"]); rows = []
    for L in (12, 3, 1):
        p = P[("CNN1D", L)]["test"]
        for col in ("sex", "age_band"):
            for g, idx in mt.groupby(col, observed=True).indices.items():
                ok = all(len(np.unique(y_te[idx, k])) == 2 for k in range(5)); lo = hi = np.nan
                if ok: b = E.patient_bootstrap(y_te[idx], p[idx], p[idx], mt["patient_id"].values[idx], n_boot=args.boot, seed=1); lo, hi = b["a_ci"]
                rows.append(dict(leads=L, subgroup=f"{col}={g}", n=len(idx), auroc=E.macro_auc(y_te[idx], p[idx]) if ok else np.nan, ci_low=lo, ci_high=hi))
    C = pd.DataFrame(rows); C.to_csv(OUT / "C_subgroups.csv", index=False); say("\n[C] subgroup AUROC (CNN, seed 0 weights)\n" + C.round(3).to_string(index=False)); done("C", t0)

# ------------------------------------------------------------------ D calibration, E conformal
if SEL & set("DE"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True); rowsD, rowsE = [], []
    for ax, L in zip(axs, (12, 1)):
        pv, pt = P[("CNN1D", L)]["val"], P[("CNN1D", L)]["test"]
        ab = [E.fit_platt(y_va[:, k], pv[:, k]) for k in range(5)]; pc = np.column_stack([E.apply_platt(pt[:, k], *ab[k]) for k in range(5)])
        rowsD.append(dict(leads=L, ece_raw=E.expected_calibration_error(y_te, pt), ece_platt=E.expected_calibration_error(y_te, pc)))
        for lab, pp, st in (("raw", pt, "--"), ("after Platt", pc, "-")):
            bins = np.linspace(0, 1, 11); ids = np.clip(np.digitize(pp.ravel(), bins[1:-1]), 0, 9); yy = y_te.ravel()
            xs = [pp.ravel()[ids == b].mean() for b in range(10) if (ids == b).sum() > 20]; ys = [yy[ids == b].mean() for b in range(10) if (ids == b).sum() > 20]; ax.plot(xs, ys, st, marker="o", ms=3, label=lab)
        ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.set_title(f"CNN, {L} lead{'s' if L > 1 else ''}"); ax.set_xlabel("predicted probability"); ax.legend(fontsize=7)
        if "E" in SEL:
            q = E.conformal_calibrate(y_va, pv, alpha=0.1); in0, in1 = E.conformal_sets(pt, q); s = E.conformal_summary(y_te, in0, in1)
            rowsE.append(dict(leads=L, coverage_pos=s.coverage_pos.mean(), coverage_neg=s.coverage_neg.mean(), singleton=s.singleton.mean(), both=s["both"].mean(), empty=s["empty"].mean()))
    axs[0].set_ylabel("observed frequency"); plt.tight_layout(); plt.savefig(OUT / "D_reliability_1_vs_12_leads.pdf"); plt.close()
    if "D" in SEL: D = pd.DataFrame(rowsD); D.to_csv(OUT / "D_calibration.csv", index=False); say("\n[D] ECE before / after Platt recalibration\n" + D.round(4).to_string(index=False))
    if "E" in SEL: Ee = pd.DataFrame(rowsE); Ee.to_csv(OUT / "E_conformal.csv", index=False); say("\n[E] conformal prediction sets, target coverage 90% (singleton = confident, both = unsure, empty = reject)\n" + Ee.round(3).to_string(index=False))

# ------------------------------------------------------------------ F, G training helpers
def train_cnn(names, seed, epochs=None):
    net, hist = E.train_deep(E.make_cnn1d(len(names), widths=WIDTHS), zin(tr, names=names), Y[tr], zin(va, names=names), Y[va], epochs=epochs or args.epochs, lr=1e-3, device=DEVICE, seed=seed, verbose=False)
    return dict(val=E.predict_deep(net, zin(va, names=names), DEVICE), test=E.predict_deep(net, zin(te, names=names), DEVICE))
if "F" in SEL:
    t0 = time.time(); R = {}
    for nm in ("II", "I", "V5", "V1"):
        R[nm] = [train_cnn([nm], s) for s in range(args.seeds)]; say(f"   lead {nm}: seeds done")
    rows = []; ref = np.mean([r["test"] for r in R["II"]], 0)
    for nm, runs in R.items():
        aucs = [E.macro_auc(y_te, r["test"]) for r in runs]; pm = np.mean([r["test"] for r in runs], 0)
        b = E.patient_bootstrap(y_te, pm, ref, pats_te, n_boot=args.boot, seed=3) if nm != "II" else dict(diff_mean=0.0, diff_ci=[0.0, 0.0])
        rows.append(dict(lead=nm, mean_auroc=float(np.mean(aucs)), sd_over_seeds=float(np.std(aucs, ddof=1)) if len(aucs) > 1 else np.nan, seed_mean_ensemble_auroc=E.macro_auc(y_te, pm), diff_vs_II=b["diff_mean"], ci_low=b["diff_ci"][0], ci_high=b["diff_ci"][1], **{c: v for c, v in zip(E.SUPERCLASSES, E.per_class_auc(y_te, pm))}))
    Fdf = pd.DataFrame(rows); Fdf.to_csv(OUT / "F_single_lead_seeds.csv", index=False); say(f"\n[F] single leads, {args.seeds} seeds each\n" + Fdf.round(4).to_string(index=False)); done("F", t0)
if "G" in SEL:
    t0 = time.time(); chosen, rows = [], []
    for k in range(1, 4):
        cand = [l for l in E.LEADS if l not in chosen]; res = {}
        for l in cand: res[l] = train_cnn(sorted(chosen + [l], key=E.LEADS.index), 0)
        best = max(cand, key=lambda l: E.macro_auc(y_va, res[l]["val"])); chosen.append(best)
        rows.append(dict(k=k, leads="+".join(sorted(chosen, key=E.LEADS.index)), added=best, val_auroc=E.macro_auc(y_va, res[best]["val"]), test_auroc=E.macro_auc(y_te, res[best]["test"]), fixed_set_test_auroc=paper_auc("CNN1D", k) if k in LEADSETS else np.nan))
        say(f"   greedy step {k}: add {best} -> {rows[-1]['leads']}")
    G = pd.DataFrame(rows); G.to_csv(OUT / "G_greedy_lead_selection.csv", index=False); say("\n[G] greedy forward selection with the CNN (one seed)\n" + G.round(4).to_string(index=False)); done("G", t0)

# ------------------------------------------------------------------ H robustness
if "H" in SEL:
    t0 = time.time(); from scipy.signal import resample_poly; rows = []
    for L in (12, 1):
        net = NETS[("CNN1D", L)].to(DEVICE); p0 = P[("CNN1D", L)]["test"]; idx = E.lead_indices(L); Xte = X_raw[te]
        def score(Xr): return E.predict_deep(net, E.apply_zscore(E.bandpass(Xr)[:, :, idx], zmean[idx], zstd[idx]), DEVICE)
        if L == 12:
            for j, ln in enumerate(E.LEADS):
                pp = score(E.perturb(Xte, "lead_off", j)); b = E.patient_bootstrap(y_te, p0, pp, pats_te, n_boot=min(args.boot, 300), seed=5)
                rows.append(dict(leads=L, condition=f"lead {ln} off", auroc=E.macro_auc(y_te, pp), drop=b["diff_mean"], ci_low=b["diff_ci"][0], ci_high=b["diff_ci"][1]))
        for fs in (50, 25):
            down = 100 // fs; Xs = resample_poly(resample_poly(Xte, 1, down, axis=1), down, 1, axis=1).astype(np.float32)[:, :Xte.shape[1]]
            pp = score(Xs); b = E.patient_bootstrap(y_te, p0, pp, pats_te, n_boot=min(args.boot, 300), seed=6)
            rows.append(dict(leads=L, condition=f"{fs} Hz then back to 100 Hz", auroc=E.macro_auc(y_te, pp), drop=b["diff_mean"], ci_low=b["diff_ci"][0], ci_high=b["diff_ci"][1]))
        net.cpu()
    H = pd.DataFrame(rows); H.to_csv(OUT / "H_robustness.csv", index=False); say("\n[H] AUROC lost (positive = worse)\n" + H.round(4).to_string(index=False)); done("H", t0)

# ------------------------------------------------------------------ I quantisation, J latency
def quantise(net, bits):
    import copy; q = copy.deepcopy(net)
    for n_, p_ in q.named_parameters():
        if p_.ndim >= 2:                            # conv / linear weights only; BN and biases stay fp32
            w = p_.data
            if bits == 16: p_.data = w.half().float()
            else:
                s = w.abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True).clamp_min(1e-12) / 127.0; p_.data = torch.round(w / s).clamp(-127, 127) * s
    return q.eval()
if "I" in SEL:
    rows = []
    for L in LEADSETS:
        net = NETS[("CNN1D", L)]; n_w = sum(p.numel() for p in net.parameters() if p.ndim >= 2); n_o = sum(p.numel() for p in net.parameters() if p.ndim < 2)
        for tag, bits, bw in (("fp32", 32, 4), ("fp16 weights", 16, 2), ("int8 weights", 8, 1)):
            q = net if bits == 32 else quantise(net, bits); pp = E.predict_deep(q.to(DEVICE), zin(te, L), DEVICE); q.cpu()
            rows.append(dict(leads=L, precision=tag, size_kb=round((n_w * bw + n_o * 4) / 1024, 1), auroc=E.macro_auc(y_te, pp), change=E.macro_auc(y_te, pp) - E.macro_auc(y_te, P[("CNN1D", L)]["test"])))
    I = pd.DataFrame(rows); I.to_csv(OUT / "I_quantisation.csv", index=False); say("\n[I] weight quantisation (simulated: weights rounded, arithmetic still float)\n" + I.round(4).to_string(index=False))
if "J" in SEL:
    torch.set_num_threads(1); rows = []
    for (k, L), net in NETS.items():
        net = net.cpu().eval(); x = torch.zeros(1, L, E.N_SAMPLES); ts = []
        with torch.no_grad():
            for _ in range(20): net(x)
            for _ in range(200): t = time.perf_counter(); net(x); ts.append((time.perf_counter() - t) * 1000)
        rows.append(dict(model=k, leads=L, median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)), threads=1))
    tf = time.perf_counter(); E.extract_features(Xf[:50], n_jobs=1); feat_ms = (time.perf_counter() - tf) / 50 * 1000
    rows.append(dict(model="feature extraction (12 leads)", leads=12, median_ms=feat_ms, p95_ms=np.nan, threads=1))
    Jd = pd.DataFrame(rows); Jd.to_csv(OUT / "J_latency_cpu.csv", index=False); say("\n[J] single-thread CPU latency per record\n" + Jd.round(2).to_string(index=False))

(OUT / "phase3_extras_summary.txt").write_text("\n".join(LOG), encoding="utf-8"); say(f"\nAll files are in {OUT.resolve()}")
