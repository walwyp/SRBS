# Datasets

The datasets are not redistributed here. Download them from their sources (Section 5.1 of the paper) and put
them in this folder under the file names below, or point the `SRBS_DATA` environment variable at another folder.

| Dataset | File name here | Source |
|---|---|---|
| Colon | `colon.mat` | scikit-feature repository |
| Leukemia | `leukemia.mat` | scikit-feature repository |
| ALLAML | `ALLAML.mat` | scikit-feature repository |
| Lung | `lung.mat` | scikit-feature repository |
| warpAR10P | `warpAR10P.mat` | scikit-feature repository |
| warpPIE10P | `warpPIE10P.mat` | scikit-feature repository |
| SCADI | `SCADI.csv` | UCI Machine Learning Repository (the CSV in the SCADI archive; label column `Classes`) |
| DBWorld | `dbworld_bodies.mat` | UCI Machine Learning Repository (`MATLAB/dbworld_bodies.mat` in the archive) |
| DrivFace | `DrivFace.mat` | UCI Machine Learning Repository (`DrivFace/DrivFace.mat` in the archive) |
| MFD (Multiple Features) | `MFD.csv` | UCI Machine Learning Repository; all six feature sets side by side (649 columns), class label in the last column, no header |
| SRBCT | `SRBCT.csv` | Khan et al. (2001), version of Mramor et al.; 2,308 gene columns, class label in the last column, no header |
| Ovarian | `ovarian.npz` | NCI/FDA Clinical Proteomics Program, PBSII (19 June 2002); arrays `X` (253 x 15,154) and `y` (0/1) |

The `.mat` files from scikit-feature hold arrays `X` and `Y`. Expected shapes (samples x features, classes):
Colon 62 x 2,000 (2), Leukemia 72 x 7,070 (2), ALLAML 72 x 7,129 (2), Lung 203 x 3,312 (5),
warpAR10P 130 x 2,400 (10), warpPIE10P 210 x 2,420 (10), SCADI 70 x 205 (7), DBWorld 64 x 4,702 (2),
DrivFace 606 x 6,400 (3), MFD 2,000 x 649 (10), SRBCT 83 x 2,308 (4), Ovarian 253 x 15,154 (2).
