# Running on a free GPU (Kaggle)

The deep ensemble (15 fine-tunings of EfficientNet-B0) is the only experiment that is impractical on a CPU.
A free Kaggle notebook with a GPU runs it. The other experiments are short on a CPU.

1. Sign in on kaggle.com, **Create > New Notebook**.
2. In the right panel: **Session options > Accelerator**: choose a GPU (T4 or P100). **Internet**: On
   (needed to clone the repository and to download the ImageNet weights of the networks).
3. **Add Input** (right panel): search *Brain Tumor MRI Dataset* by Masoud Nickparvar and add it. It appears
   under `/kaggle/input/`; find its exact path with `!ls /kaggle/input`.
4. Paste and run these cells (replace the path of `ELGMF_DATA_DIR` by the one of step 3: the folder that
   contains `Training/` and `Testing/`):

```python
!git clone https://github.com/oscarvianney/elgmf.git
%cd elgmf
!pip install -q scikit-image seaborn
```

```python
import os
os.environ["ELGMF_DATA_DIR"] = "/kaggle/input/brain-tumor-mri-dataset"   # check with !ls /kaggle/input
os.environ["ELGMF_NUM_WORKERS"] = "2"
!python scripts/check_dataset.py
```

```python
# the folds of the paper come from splits/folds.json (committed in the repository)
!python scripts/run_deep_ensemble.py --members 3 --device cuda
```

```python
# download the 15 small result files
!zip -r deep_ensemble.zip results/deep_ensemble
```

5. When the run is over, download `deep_ensemble.zip` from the **Output** tab (use **Save Version** if the
   session is long, so that the outputs are kept). Unzip it into `results/` of your local copy, then run
   `python scripts/analyze_deep_ensemble.py --members 3` locally, where `results/predictions/` exists.

A Kaggle session lasts at most 12 hours and the notebook stops when it is idle. The script skips every
member that is already saved, so rerun the same cell after an interruption (keep the files with Save Version,
or download the partial `results/deep_ensemble` before the session ends).

Check the time of the first member in the printed log (`elapsed ... remaining about ...`) before leaving the
notebook alone.

Google Colab works the same way, but the dataset must be downloaded with the Kaggle API (a `kaggle.json`
token) or copied from Google Drive; point `ELGMF_DATA_DIR` to its folder.
