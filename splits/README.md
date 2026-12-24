# splits/

`image_list.csv` and `folds.json` are written by `python scripts/export_splits.py`. They fix the list of
the 7,023 images and the exact train / Val-Calib / Val-Tune / test indices of the five folds
(StratifiedKFold, seed 42), so that every machine (Windows, Linux, Kaggle, Colab) uses the same folds
whatever the order in which its file system lists the files. Commit both files.
