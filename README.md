# Hyperspectral imaging of corn leaves under two nitrogen treatments

**Jingbo Yue and Sourav Mohapatra · Purdue University · ABE 530 · Fall 2025**

Can a whole-leaf spectral summary distinguish treatment groups? Where within a leaf does the model assign higher scores to treatment N2? We examined **40 corn leaves**, 20 per treatment, with 364 bands per pixel.

[Analysis notebook](code/pheno_project.ipynb) · [Original comparison figure](media/leaf-comparison.png) · [Leaf-level reanalysis](analysis/leaf_cv.py)

![The same pair of leaves shown at band index 182, as three spectral clusters, and as N2 scores.](media/leaf-maps.gif)

## Reading the maps

The two rows follow one N1 leaf and one N2 leaf selected from the notebook. The animation presents three views of these samples, taken from the saved comparison figure in Step 32.

1. **Single band.** Band index 182 shows the spatial structure of the two leaves.
2. **Spectral clusters.** K-means groups pixels using three principal components fitted separately for each leaf. Cluster colors apply within a leaf. Their anatomical meaning would require independent annotation.
3. **Treatment scores.** Brighter pixels received higher N2 scores. The upper leaf shows more variation along its length. Each pixel inherited the treatment label of its source leaf. These scores cannot establish local nitrogen concentration.

The pixel model sampled up to 600 pixels per leaf and separated 30 training leaves from 10 test leaves before fitting a scaler, ten principal components and logistic regression. The two displayed leaves are illustrative examples. The maps alone do not measure held-out accuracy.

## Leaf-level analysis and reproducibility

The five predictors were mean NDVI, mean orange–red contrast and mean reflectance near 550, 680 and 800 nm. The original notebook reports **80% mean accuracy** for a 200-tree random forest in stratified five-fold validation by leaf. This is an archived result. Two implementation details matter when interpreting it.

- Step 4 normalizes the orange–red difference by orange plus red. The batch computation uses twice the orange value. The default reanalysis uses the first definition and provides a switch to check the second.
- The earlier logistic regression and SVM comparison standardized features before cross-validation. The reanalysis estimates scaling inside each training fold. The random forest used unscaled features.

The raw spectral cubes and masks are unavailable in this repository. The revised protocol has synthetic tests. Its accuracy on the 40 leaves remains unverified.

```sh
python -m pip install -r analysis/requirements.txt
python analysis/test_leaf.py
```

With authorized access to the original data, set the final argument to the directory containing `groundtruth.xlsx` (columns `file_name` and `treatment`), `raw_data/<file_name>.npz` (first array is the cube) and `seg_data/<file_name>.npz` (key `leaf_mask`).

```sh
python analysis/leaf_cv.py /path/to/CornHSI
python analysis/leaf_cv.py --legacy-ratio /path/to/CornHSI
```

## Attribution

This repository documents a joint course project. Please credit both authors when citing the work. No repository-wide license is granted. Existing third-party notices apply to their respective materials.
