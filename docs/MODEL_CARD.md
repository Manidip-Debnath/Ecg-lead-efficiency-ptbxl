# Model card: lead-efficient ECG classifiers (PTB-XL)

| | |
|---|---|
| **Task** | Multi-label classification of 10 s ECGs into five diagnostic superclasses: NORM, MI, STTC, CD, HYP |
| **Inputs** | 12, 6 (limb), 3 (I, II, V2), 2 (I, II) or 1 (II) leads at 100 Hz, band-pass 0.5 to 40 Hz |
| **Models** | Logistic regression, random forest, XGBoost, MLP (hand-crafted features); 1D CNN (190,405 parameters), ResNet1D (1,025,733) |
| **Training data** | PTB-XL v1.0.3 folds 1 to 8 (17,084 records); validation fold 9; test fold 10 |
| **Primary metric** | Macro AUROC on fold 10: 0.930 (12 leads), 0.917 (3), 0.862 (1) for the 1D CNN |
| **Calibration** | Per-class Platt or isotonic regression fitted on validation; mean ECE 0.103 to 0.007 |

## Intended use
Research on how many ECG leads a model needs. A teaching and benchmarking study.

## Not intended for
Clinical decisions or diagnosis. The models were not validated on external data or on real wearable recordings.

## Known limitations
- Single centre (1989 to 1996); no external validation.
- Clinical leads stand in for wearable signals.
- With one lead, hypertrophy (0.805) and infarction (0.833) are much weaker than with 12 leads; a negative single-lead result must not rule them out.
- Training labels are about 68 % human-validated; test labels 100 %.
- Hypertrophy is the hardest class even with 12 leads (sensitivity 0.645, precision 0.575).

## Data and ethics
PTB-XL is public, pseudonymised and licensed CC BY 4.0 (Wagner et al., 2020). No personal data are added here.
