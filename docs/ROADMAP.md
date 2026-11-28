# Roadmap: planned experiments

These are **designs, not results**. None of them has been run. Each one answers a limitation listed in the reports.

| # | Experiment | Question | Design | Needs |
|---|---|---|---|---|
| 1 | Best lead subsets | Is I, II, V2 the best 3-lead set? | Train the same CNN on all 220 subsets of 3 leads (or a greedy search), rank by validation AUROC, confirm on the test fold with bootstrap | PTB-XL, GPU |
| 2 | Lead-dropout network | Can one model serve any lead subset? | Randomly zero leads during training; evaluate on all five lead sets against the per-set models | PTB-XL, GPU |
| 3 | External validation | Do the results transfer? | Evaluate trained models on the PhysioNet/CinC 2021 training collections (label mapping to the 5 superclasses) | extra datasets |
| 4 | Wearable simulation | How much does a real patch or watch cost? | Add motion artefact, electrode-placement variation and 125 to 250 Hz resampling to lead I or II | PTB-XL |
| 5 | Stronger feature baseline | Does the deep advantage survive better features? | Add NeuroKit2 delineation and wavelet features; retune the four feature models | PTB-XL |
| 6 | Explain H2 | Why does the gap grow with fewer leads? | Compare feature importance and per-feature loss between lead sets; ablate waveform-shape information | PTB-XL |
| 7 | Operating points | What sensitivity at fixed specificity? | Report sensitivity at 90 % specificity per class and lead set | PTB-XL |
| 8 | Subgroups | Is performance fair across age and sex? | Stratify the test fold; bootstrap intervals per subgroup | PTB-XL metadata |
| 9 | Other models | Do transformers or pretrained ECG models help? | Same pipeline with a small transformer or a pretrained encoder | GPU |

Contributions are welcome; see [CONTRIBUTING.md](../CONTRIBUTING.md).
