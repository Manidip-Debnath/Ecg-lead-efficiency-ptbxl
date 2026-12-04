# Data statement

* Dataset: PTB-XL v1.0.3 (Wagner et al., 2020/2022), PhysioNet, DOI 10.13026/kfzx-aw45, licence CC BY 4.0, open access: https://physionet.org/content/ptb-xl/1.0.3/
* 21,799 ECG records of 18,869 patients from one centre; 21,388 carry at least one diagnostic superclass label (NORM, MI, STTC, CD, HYP).
* Used at 100 Hz, 12 leads, 10 s. Official patient-wise split: folds 1-8 train, 9 validation, 10 test.
* Labels come from cardiologist reports and automatic interpretation; only part of the training labels were human-validated (all of folds 9 and 10).
* Not included: external validation, clinical deployment. The data are NOT redistributed here; download them from PhysioNet.
* Seeds and configuration: configs/experiment.json. Software versions: requirements.txt.
