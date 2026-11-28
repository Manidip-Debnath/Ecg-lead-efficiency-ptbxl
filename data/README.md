# Data

The dataset is **not** stored in this repository (it is several GB).

**PTB-XL v1.0.3** | https://physionet.org/content/ptb-xl/1.0.3/ | DOI 10.13026/kfzx-aw45 | CC BY 4.0
Wagner, P., et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154.

```bash
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
```

## Small subset for sharing
`make_data_subset.py` builds a zip with the metadata CSVs and the 100 Hz records (`.dat`/`.hea`) of the test fold first, then more folds until a size limit is reached:

```bash
python make_data_subset.py /path/to/ptb-xl-1.0.3 PTBXL_data_subset.zip --limit-mb 150
```
