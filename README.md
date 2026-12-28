# Hyperspectral imaging of corn leaves under two nitrogen treatments

**Jingbo Yue and Sourav Mohapatra · Purdue University · ABE 530 · Fall 2025**

This study compared **40 corn leaves** under two nitrogen treatments (20 per group) using 364-band hyperspectral images. Whole-leaf spectra characterized differences between groups. Pixel-level models mapped variation within individual leaves.

[Results and corrections](docs/README.md) · [Methods poster (PDF)](media/phenotyping-poster.pdf) · [Analysis notebook](code/pheno_project.ipynb) · [Original comparison figure](media/leaf-comparison.png) · [Leaf-level reanalysis](analysis/leaf_cv.py)

![Corn leaf comparison, spectral derivatives, classification, pixel clusters, autoencoder training and regional measurements.](media/leaf-maps.gif)

## Reading the experiments

The animation and poster use saved figures and numerical outputs from the original notebook. The moving divider compares two views of the same leaves. It does not represent a time series.

| Notebook steps | Analysis | Interpretation |
|---|---|---|
| 4, 6–8, 24 | Reflectance, spectral indices, first derivatives and PCA | The first two principal components explain 83.0% and 16.2% of the variation across 40 mean spectra. The derivative plot shows group means with one standard deviation of shading. |
| 9–10, 12–14 | Logistic regression, RBF SVM, PLS-DA and random forest | The original feature ranking used a separate 400-tree forest trained on all leaves. The 200-tree forest was used for cross-validation. See the preprocessing caveats below. |
| 11, 15 | Pooled pixel PCA and K-means | Three principal components captured 89.6%, 8.1% and 1.1% of the sampled spectral variance. Both clusters from a separate two-cluster fit contained pixels from both treatments. |
| 22–23 | PCA false color and K-means | Three principal components of one leaf supply the RGB channels. K-means groups the three-component scores into three clusters. Anatomical labels require separate masks. |
| 25 | Nonlinear spectral compression | A PyTorch autoencoder compressed 24,000 sampled spectra from 364 bands to three latent values through layers of 64 and 16 units. The training trace sums batch mean squared errors for each of 20 epochs. |
| 16–18, 32–33 | Spatial scores and anatomy | In the illustrated N1 leaf, the mean N2 score was 0.756 along the edge and 0.318 in the midrib. These are measurements from one example. |

## Interpreting the treatment maps

A pixel classifier used 600 sampled spectra per leaf. The split kept 30 training leaves separate from 10 test leaves. Scaling, ten principal components and logistic regression were fitted on the training pixels. The saved confusion matrix gives **3,981/6,000 correct (66.35%)** on the held-out leaves. Pixels within a leaf are correlated. The original slides overstate this accuracy. The [methods notes](docs/README.md) document the discrepancy and the different evaluation protocols.

Brighter pixels indicate higher model scores for N2. Each pixel inherited its leaf’s treatment label. Estimating local nitrogen concentrations would require independent measurements.

## Leaf-level analysis and reproducibility

The five predictors were mean NDVI, mean orange–red contrast and mean reflectance near 550, 680 and 800 nm. The original notebook reports **80% mean accuracy** for a 200-tree random forest in stratified five-fold validation by leaf. This is an archived result. Two implementation details matter when interpreting it.

- Step 4 normalizes the orange–red difference by orange plus red. The batch computation uses twice the orange value. The default reanalysis uses the first definition and provides a switch to check the second.
- The earlier logistic regression and SVM comparison standardized features before cross-validation. PLS-DA also used a redundant global scaling step before internal model scaling and a different fold assignment. The reanalysis estimates scaling inside each training fold. The random forest used unscaled features.

The raw spectral cubes, labels and masks are unavailable in this repository. The revised protocol has synthetic tests. Its accuracy on the 40 leaves remains unverified.

```sh
python -m pip install -r analysis/requirements.txt
python analysis/test_leaf.py
```

With authorized access to the original data, set the final argument to the directory containing `groundtruth.xlsx` (columns `file_name` and `treatment`), `raw_data/<file_name>.npz` (key `arr_0` or a single array) and `seg_data/<file_name>.npz` (key `leaf_mask`).

```sh
python analysis/leaf_cv.py /path/to/CornHSI
python analysis/leaf_cv.py --legacy-ratio /path/to/CornHSI
# Optional descriptive export with all seven region masks
python analysis/leaf_cv.py --region-csv regions.csv /path/to/CornHSI
```

## Attribution

This repository documents a joint course project. Please credit both authors when citing the work. No repository-wide license is granted. Existing third-party notices apply to their respective materials.
