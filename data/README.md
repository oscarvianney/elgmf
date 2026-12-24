# Data folder

Put the dataset here (it is not part of the repository):

```
data/BT-dataset-4-class/
    Training/{glioma,meningioma,notumor,pituitary}/*.jpg
    Testing/{glioma,meningioma,notumor,pituitary}/*.jpg
```

This is the layout of the Kaggle "Brain Tumor MRI Dataset" (M. Nickparvar, 2021,
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset, DOI 10.34740/KAGGLE/DSV/2645886).
Rename the unzipped folder to `BT-dataset-4-class`, or point to it with the environment variable
`ELGMF_DATA_DIR` (see the README). Check the folder with `python scripts/check_dataset.py`.
