# Batch inference: python inference.py --record path/to/record_lr --leads 12   (WFDB, 100 Hz, 12 leads)  or  --npy file.npy (array 1000 x 12).
# Prints the five class probabilities and the binary calls from the validation-tuned thresholds.
import argparse, json, sys, pathlib
import numpy as np, torch
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE / "src"))
import ecglib as E
ap = argparse.ArgumentParser(); ap.add_argument("--record"); ap.add_argument("--npy"); ap.add_argument("--leads", type=int, default=12, choices=[12, 6, 3, 2, 1]); a = ap.parse_args()
meta = json.loads((HERE / "models" / "meta.json").read_text())
if a.npy: sig = np.load(a.npy).astype("float32")
else:
    import wfdb; rec = wfdb.rdrecord(a.record); order = [rec.sig_name.index(n) for n in E.LEADS]; sig = rec.p_signal[:, order].astype("float32")
assert sig.shape == (1000, 12), f"expected 1000 x 12 at 100 Hz, got {sig.shape}"
idx = E.lead_indices(a.leads); zm, zs = np.load(HERE / "models" / "zmean.npy"), np.load(HERE / "models" / "zstd.npy")
x = E.apply_zscore(E.bandpass(sig[None])[:, :, idx], zm[idx], zs[idx])
net = E.make_cnn1d(a.leads, widths=tuple(meta["widths"])); net.load_state_dict(torch.load(HERE / "models" / f"cnn1d_{a.leads}leads.pt")); p = E.predict_deep(net, x)[0]
thr = np.array(meta["thresholds"][str(a.leads)])
for c, pr, t in zip(meta["classes"], p, thr): print(f"{c:5s} probability {pr:.3f}  threshold {t:.2f}  -> {'POSITIVE' if pr >= t else 'negative'}")
