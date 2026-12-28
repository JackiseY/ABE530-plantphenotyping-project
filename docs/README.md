# Corn leaf phenotyping · Results and corrections

This note accompanies the [annotated notebook](../code/pheno_project.ipynb) and the [methods poster](../media/phenotyping-poster.pdf). The [original course slides](ABE-530-Final-PPT.pptx) remain an unedited historical submission. The distinctions below supersede the affected slide captions. The notebook contains saved outputs. The original spectral cubes, segmentation masks and treatment spreadsheet are required for a new analysis.

## Spectra and indices

- **Slides 3, 6–7.** The range 400–1000 nm does not describe the 364 wavelengths used in the calculations. For zero-based band index *b*, the notebook assigns 461.7562 + 1.3330 × (*b* + 50) nm. This gives 528.41–1012.29 nm, with band 182 at 771.01 nm. This is the notebook calibration, not an independent sensor calibration.
- The notebook selects the nearest available bands. NDVI uses (R₈₀₀ − R₆₈₀) / (R₈₀₀ + R₆₈₀ + ε), with ε = 10⁻⁸. The slide formula using 700 and 670 nm differs from both implementations of the variable called OCAR. Step 4 and the regional analysis divide R₆₃₀ − R₆₈₀ by R₆₃₀ + R₆₈₀ + ε. The Step 6 batch loop uses 2R₆₃₀ + ε as the denominator. The revised analysis calls this feature **orange–red contrast** and offers both definitions for sensitivity checks.
- **Slide 8.** At fixed positive near-infrared reflectance, lower red reflectance increases NDVI. These group comparisons alone cannot identify a chlorophyll mechanism. A displayed p-value of 0.0000 reflects rounding. The original tests were exploratory and lacked a multiple-comparison adjustment.

## What each accuracy measures

| Record | Unit and evaluation | Interpretation |
|---|---|---|
| Slide 9, two indices | 11 of 12 test leaves (91.7%) in the slide figure | The matching training procedure is unavailable. Step 9 instead uses five predictors and reports 9 of 10. |
| Step 10 and slide 11, PLS-DA | 7 of 10 test leaves (70%), five-fold mean 80% | Values of 0.70 and 0.80 are fractions. These folds used KFold and differ from Step 12. |
| Step 12, logistic regression and RBF SVM | Five-fold means of 80% and 85%, respectively | Standardization was fitted before cross-validation. These are historical figures only. |
| Step 12, random forest | 80% mean accuracy across five stratified folds of eight leaves, fold SD about 12.7 percentage points | The 200-tree forest used five unscaled features with the batch denominator. The 400-tree forest in Step 13 estimated feature importance on all leaves. |
| Step 14, ROC curves | AUC on one ten-leaf test set | AUC measures ranking. It cannot be substituted for cross-validated accuracy. |
| Step 16 and slides 12, 15, pixel classifier | 3,981 correct out of 6,000 sampled pixels (66.35%) on ten held-out leaves | The saved matrix does not support the approximately 88% figure in the slides. |

In the original leaf-level analysis, standardization for logistic regression and the SVM used data outside the training partition. Step 10 also used a global scaler before PLS regression, which internally scaled each fit again. The [revised comparison](../analysis/leaf_cv.py) fits preprocessing within each training fold and gives all four classifiers the same stratified splits. It uses three PLS components and a decision threshold of 0.5. Synthetic tests cover the implementation. There is no new estimate of accuracy on the original leaves.

## What the clusters represent

Step 15 fitted K-means to standardized pixel spectra from all 40 leaves. The first cluster contained 8,052 N1 and 6,566 N2 pixels. The second contained 3,948 N1 and 5,434 N2 pixels. Both treatments appear in both clusters. The two-dimensional PCA projection was used for display. Step 23 instead fitted three clusters to the first three principal component scores within a single leaf. The cluster colors have no fixed anatomical or treatment meaning.

## Spatial interpretation

The pixel classifier used 600 spectra per leaf, with 18,000 training spectra from 30 leaves. Scaling and PCA were fitted on the training pixels. The saved Step 16 counts are:

| Source leaf | Predicted N1 | Predicted N2 |
|---|---:|---:|
| N1 | 1,464 | 936 |
| N2 | 1,083 | 2,517 |

Pixels share their source leaf’s treatment label and are correlated within leaves. Accuracy here measures agreement with that inherited label. It cannot validate tissue identity or local nitrogen concentration. The N1 example has mean N2 scores of 0.318 in the midrib and 0.756 along the edge. This single example cannot establish a treatment effect.

- Steps 20–21 include training leaves in pooled summaries and average along image rows. A base-to-tip gradient would require anatomical registration and independent evaluation.
- Steps 22–25 visualize an individual leaf’s spectral clusters and compress sampled spectra with an autoencoder. Neither result demonstrates classification accuracy or independently verified tissue boundaries.
- Steps 26–30 requested `rib_mask` where the files used `mrib_mask`. The saved table has six regions per leaf (240 rows). The revised exporter accepts either spelling, requires all seven masks and produces 280 rows for a complete dataset. The regions overlap and repeat within leaves. Treating the rows as independent observations in a pooled ANOVA cannot support regional inference. The export is descriptive.

[Demo.ipynb](../code/Demo.ipynb) illustrates continuous PLS regression separately from the study’s treatment classification.
