# Presentation Q&A preparation

Short answers (20 to 30 seconds each). Numbers come from `results/`.

| Question | Answer |
|---|---|
| Why AUROC as the main metric? | It is threshold-free, robust to class imbalance and the PTB-XL benchmark metric, so results are comparable. Thresholded metrics (F1, sensitivity, MCC) are reported as well. |
| Why do 3 leads beat the 6 limb leads? | III, aVR, aVL and aVF are linear combinations of I and II, so the limb set has only two independent signals. V2 adds a chest-plane view. |
| Why was H2 reversed? | The deep-versus-feature gap grew by 0.011 (CI -0.020 to -0.001). Plausible reason: with one lead the hand-crafted features have little left to summarise, while a network still uses the full waveform shape. Not tested directly; the effect is small. |
| Could the test set leak? | No patient appears in two folds (checked by an automated test); scaling, feature selection, tuning, thresholds and calibration use training or validation data only. |
| Does it work on a real smartwatch? | Not validated. Clinical leads are only a proxy for wearable signals. Real single-lead data is future work. |
| Why recalibrate? | Raw networks are overconfident (ECE 0.07 to 0.12). Platt or isotonic regression on the validation fold brings ECE to 0.003 to 0.009 without changing AUROC. |
| Why 3 seeds and a bootstrap? | Seed standard deviation is at most 0.0031 AUROC; the patient-level bootstrap (2,000 resamples) gives paired confidence intervals. |
| Why not a transformer? | Out of scope for the time and compute budget; ResNets led the PTB-XL benchmark. Listed as future work. |
| What is the clinical message? | One lead for general screening; never to rule out infarction or hypertrophy; three leads with a chest lead recover most of the 12-lead performance. |
| What would you do next? | External validation, real wearable recordings, and one lead-dropout network for any lead subset. |

## Hard questions to expect
- *"Your feature baseline is weak."* True: own R-peak detector, no NeuroKit2 or wavelet features. This may exaggerate the deep advantage; listed under limitations.
- *"Single centre, 1989 to 1996."* True; no external validation yet.
- *"Why is hypertrophy so poor?"* It is the hardest class even with 12 leads (sensitivity 0.645, precision 0.575) and depends on chest leads.
