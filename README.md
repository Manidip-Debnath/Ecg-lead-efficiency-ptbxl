<p align="center"><img src="assets/banner.png" alt="Lead-Efficient ECG Classification on PTB-XL" width="100%"></p>

<p align="center">
  <img alt="CI" src="https://github.com/Manidip-Debnath/Ecg-lead-efficiency-ptbxl/actions/workflows/ci.yml/badge.svg">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11-887149?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.15-111111?logo=pytorch">
  <img alt="Dataset" src="https://img.shields.io/badge/data-PTB--XL%201.0.3-C9A24D">
  <img alt="License" src="https://img.shields.io/badge/code-MIT-887149">
  <img alt="Course" src="https://img.shields.io/badge/CSI%205170%2F4170-Oakland%20University-111111">
</p>

> **Question.** How much accuracy does an ECG classifier lose with 6, 3, 2 or 1 lead instead of 12, and do feature-based or deep models degrade more gracefully?
> **Short answer.** One lead still reaches **0.862** macro AUROC, three leads **0.917**, twelve **0.930**. Deep models lead at every lead count, and a single lead must not be used to rule out infarction or hypertrophy.

Manidip Debnath ([manidipdeb@oakland.edu](mailto:manidipdeb@oakland.edu)) | CSI 5170/4170 Machine Learning, Fall 2026 | Oakland University | Instructor: Dr. Mohammad Wardat

---

## At a glance
| 12 leads | 3 leads (I, II, V2) | 1 lead (II) | Best model | Test set |
|:-:|:-:|:-:|:-:|:-:|
| **0.930** | **0.917** | **0.862** | 1D CNN / ResNet1D | 2,158 ECGs, patient-wise |

## Quick navigation
| | |
|---|---|
| [Key results](#key-results) | [Pipeline](#pipeline) |
| [Figures](#figures) | [Presentation](#presentation) |
| [Reports](#reports) | [Reproduce](#reproduce) |
| [Repository map](#repository-map) | [Limitations](#limitations) |
| [Model card](docs/MODEL_CARD.md) | [FAQ](#faq) |
| [Interactive explorer](docs/explorer.html) | [Q&A preparation](docs/QA_PREP.md) |

## Key results
Test fold 10 (2,158 ECGs), macro AUROC. Deep models are the mean of 3 seeds; 95 % patient-bootstrap intervals are about +/-0.01.

| Model | 12 leads | 6 | 3 | 2 | 1 |
|---|:-:|:-:|:-:|:-:|:-:|
| Prior only (floor) | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Logistic regression | 0.871 | 0.840 | 0.845 | 0.833 | 0.786 |
| Random forest | 0.885 | 0.858 | 0.867 | 0.858 | 0.810 |
| XGBoost | 0.891 | 0.859 | 0.870 | 0.859 | 0.812 |
| MLP | 0.891 | 0.859 | 0.872 | 0.857 | 0.807 |
| **1D CNN** | **0.930** | **0.899** | **0.917** | **0.900** | **0.862** |
| **ResNet1D** | **0.930** | 0.898 | 0.915 | 0.898 | **0.862** |

| Hypothesis | Estimate (95 % CI) | Verdict |
|---|---|---|
| **H1** deep beats feature models at 12 leads | +0.039 (+0.033, +0.046) | Supported |
| **H2** the gap narrows as leads are removed | -0.011 (-0.020, -0.001) | Reversed (weak) |
| **H3** MI loses more than conduction disturbance (CD) | +0.053 (+0.031, +0.077) | Supported |

<details>
<summary><b>More findings</b> (click to expand)</summary>

- **Per class, 12 to 1 lead (AUROC lost):** hypertrophy 0.106, MI 0.095, STTC 0.058, NORM 0.044, CD 0.042.
- **Single leads (3 seeds):** II 0.862, V5 0.863, I 0.838, V1 0.823.
- **Thresholded metrics (12 leads):** macro F1 0.750, balanced accuracy 0.833, MCC 0.674; hypertrophy precision only 0.575.
- **Calibration:** raw networks are overconfident (mean ECE 0.103); Platt / isotonic recalibration gives 0.007.
- **Noise at 5 dB:** AUROC loss 0.012 to 0.034 as deployed; up to 0.055 for the 1-lead CNN in the worst case.
</details>

## Pipeline
```mermaid
flowchart LR
    A[PTB-XL<br/>21,388 ECGs] --> B[Patient-wise split<br/>train 1-8 / val 9 / test 10]
    B --> C[Lead subsets<br/>12, 6, 3, 2, 1]
    C --> D[Band-pass 0.5-40 Hz<br/>z-score]
    D --> E1[Feature branch<br/>R-peaks, ~15 features per lead<br/>LogReg / RF / XGBoost / MLP]
    D --> E2[Deep branch<br/>1D CNN / ResNet1D<br/>3 seeds]
    E1 --> F[Validation: thresholds<br/>Platt / isotonic]
    E2 --> F
    F --> G[Test fold, used once<br/>AUROC, bootstrap CI, noise, ECE]
    style A fill:#111111,color:#C9A24D
    style G fill:#887149,color:#ffffff
```
Every choice (scaling, feature selection, hyperparameters, thresholds, calibration) uses training or validation data only.

## Figures
<table>
<tr>
<td width="50%"><img src="assets/fig_auroc.png" alt="AUROC vs leads"><br><sub><b>AUROC against number of leads.</b> Deep models stay above feature models.</sub></td>
<td width="50%"><img src="assets/fig_class.png" alt="Per-class AUROC"><br><sub><b>Per-class AUROC (ResNet1D).</b> Hypertrophy and MI lose most.</sub></td>
</tr>
<tr>
<td><img src="assets/fig_ece.png" alt="Calibration"><br><sub><b>Calibration.</b> ECE before and after recalibration.</sub></td>
<td><img src="assets/fig_noise.png" alt="Noise robustness"><br><sub><b>Noise.</b> AUROC lost at 5 dB SNR.</sub></td>
</tr>
</table>

## Interactive explorer
Open [`docs/explorer.html`](docs/explorer.html) in a browser (download the file, or clone the repo): pick 12, 6, 3, 2 or 1 lead and see the model comparison, the loss per diagnosis and the practical note. It needs no server and no dataset.

## Presentation
Full deck (40 slides), a **18-slide 15-minute version that still covers every guideline item** ([PPTX](docs/slides/Presentation_ECG_Lead_Efficiency_15min.pptx), [PDF](docs/slides/Presentation_ECG_Lead_Efficiency_15min.pdf)), and a 15-slide short version for 10 minutes. The full deck follows the course guidelines (title, goals, background, methodology, evaluation, limitations, future work, references, Q&A): [`docs/slides/Presentation_ECG_Lead_Efficiency.pptx`](docs/slides/Presentation_ECG_Lead_Efficiency.pptx) and [PDF](docs/slides/Presentation_ECG_Lead_Efficiency.pdf); short version: [PPTX](docs/slides/Presentation_ECG_Lead_Efficiency_SHORT.pptx), [PDF](docs/slides/Presentation_ECG_Lead_Efficiency_SHORT.pdf). Talk preparation: [Q&A notes](docs/QA_PREP.md).

<table>
<tr>
<td><img src="assets/slide_1.png"></td><td><img src="assets/slide_2.png"></td><td><img src="assets/slide_12.png"></td>
</tr>
<tr>
<td><img src="assets/slide_19.png"></td><td><img src="assets/slide_27.png"></td><td><img src="assets/slide_28.png"></td>
</tr>
</table>

## Reports
| Document | File |
|---|---|
| Phase 3 final report (IEEE format, 15 pages) | [`docs/reports/Phase3_Report_IEEE_Manidip_Debnath.pdf`](docs/reports/Phase3_Report_IEEE_Manidip_Debnath.pdf) |
| Analysis report (data, approach, findings, pros and cons, future scope) | [`docs/reports/Analysis_Report_Manidip_Debnath.pdf`](docs/reports/Analysis_Report_Manidip_Debnath.pdf) |
| LaTeX source of the Phase 3 report | [`docs/reports/source/`](docs/reports/source/) |

## Reproduce
```bash
git clone https://github.com/Manidip-Debnath/Ecg-lead-efficiency-ptbxl.git
cd Ecg-lead-efficiency-ptbxl
pip install -r requirements.txt            # Python 3.11, CUDA GPU recommended
```
1. **Get the data** (not stored here; see [`data/README.md`](data/README.md)): PTB-XL v1.0.3, https://physionet.org/content/ptb-xl/1.0.3/ (CC BY 4.0, DOI 10.13026/kfzx-aw45). Unzip so that `ptbxl_database.csv` is in `notebooks/data/`.
2. **Run** `notebooks/ECG_Lead_Efficiency_Notebook_v8_GPU_clean.ipynb` top to bottom (about 21 minutes on one GPU with saved checkpoints).
3. **Just look** at the finished run: [`notebooks/..._EXECUTED_with_output.ipynb`](notebooks/ECG_Lead_Efficiency_Notebook_v8_GPU_EXECUTED_with_output.ipynb) has output in all 68 code cells (NVIDIA RTX PRO 6000 Blackwell, CUDA 13.2); all text output is also in [`results/results_log_all_cells.txt`](results/results_log_all_cells.txt).
4. **Tests:** `cd notebooks && python -c "import ecg_tests as T; T.run_blackbox(scale=0.05)"`.

## Trained models and Phase 3 extras
- [`release/`](release/): the trained weights (`models/`: CNNs for 12, 6, 3, 2 and 1 leads and the 12-lead ResNet1D), `inference.py`, tests, configs, result tables, model card and data statement. See [`release/README.md`](release/README.md).
- Extra analyses on the saved weights ([`release/extras/phase3_extras.py`](release/extras/phase3_extras.py), [notebook with output](notebooks/Phase3_Extras_Notebook_EXECUTED_with_output.ipynb), about 15 minutes on one GPU): AUPRC, per-class loss, sex and age subgroups, calibration, conformal sets, 3-seed single leads, greedy lead search, lead-off and sampling-rate tests, int8 weights, CPU latency. Results are in [`results/phase3_extras/`](results/phase3_extras/).
- Experiment tracking: [`release/mlflow.db`](release/mlflow.db) holds 50 MLflow runs; rebuild with `python release/extras/log_to_mlflow.py`.

## Repository map
```
.
|-- notebooks/
|   |-- ECG_Lead_Efficiency_Notebook_v8_GPU_clean.ipynb          full pipeline
|   |-- ECG_Lead_Efficiency_Notebook_v8_GPU_EXECUTED_with_output.ipynb
|   |-- ecglib.py        preprocessing, features, models, statistics, calibration
|   |-- ecg_tests.py     black-box, white-box, integration, mutation tests
|   `-- archive/         earlier notebook versions (v5 to v7d, synthetic checks)
|-- docs/
|   |-- MODEL_CARD.md    intended use, limits, ethics
|   |-- reports/         Phase 3 IEEE report, analysis report, LaTeX source
|   `-- slides/          presentation (.pptx and .pdf)
|-- results/             result tables (CSV), the full text log of the executed run, phase3_extras/
|-- release/             trained weights, inference script, tests, extras code, MLflow log
|-- scripts/             make_figures.py rebuilds the figures from results/*.csv
|-- Makefile, pyproject.toml, .pre-commit-config.yaml
|-- data/                dataset instructions and a subset builder
|-- assets/              images used in this README
`-- .github/workflows/   continuous integration
```

## Results as data
Every number in the figures is stored as CSV in [`results/`](results/) and the figures are rebuilt without the dataset or a GPU:
```bash
make figures      # python scripts/make_figures.py -> assets/*.png
make test         # reduced black-box test suite
make help         # all commands
```

## FAQ
<details><summary><b>Why does a model with 3 leads beat the 6 limb leads?</b></summary>
III, aVR, aVL and aVF are linear combinations of I and II, so the six limb leads hold only two independent signals. V2 adds a chest-plane view.
</details>
<details><summary><b>Is a single lead enough?</b></summary>
For general screening yes (AUROC 0.862). Not for ruling out infarction (0.833) or hypertrophy (0.805); see the <a href="docs/MODEL_CARD.md">model card</a>.
</details>
<details><summary><b>Why was H2 reversed?</b></summary>
The deep-versus-feature gap grew by 0.011 instead of shrinking (CI -0.020 to -0.001). A plausible reason is that a network can still use the whole waveform shape of one lead; this was not tested directly.
</details>
<details><summary><b>Can I run it without the dataset?</b></summary>
Yes: <code>make figures</code> and <code>make test</code> need no data. The full pipeline needs PTB-XL (see <a href="data/README.md">data/README.md</a>).
</details>

## Roadmap
- [x] 12 / 6 / 3 / 2 / 1 lead comparison with bootstrap statistics
- [x] Calibration, noise, per-class and single-lead analyses
- [ ] Best 3-lead subset search, lead-dropout network, external validation, wearable simulation (designs in [docs/ROADMAP.md](docs/ROADMAP.md), not yet run)

## Setup used
Python 3.11.16, PyTorch 2.15, scikit-learn 1.9.1, XGBoost 3.2.0, wfdb 5.17.0, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, MLflow; test suite of 176,773 cases, 98.2 % branch coverage, 100 % mutation score.

## Limitations
Single centre, no external validation; clinical leads only stand in for wearable signals; training labels are about 68 % human-validated; own feature extractor instead of NeuroKit2; deep hyperparameters tuned at 12 leads only; H2 is weak evidence. See the reports for details and future work.

## License and citation
Code: MIT ([`LICENSE`](LICENSE)). Data: PTB-XL, CC BY 4.0, Wagner et al. (2020), *Scientific Data* 7, 154. Citation metadata: [`CITATION.cff`](CITATION.cff).
