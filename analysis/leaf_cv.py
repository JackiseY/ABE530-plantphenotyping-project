"""Revised leaf-level comparison. Results require the original 40 cubes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

WAVELENGTHS = (np.arange(364) + 50) * 1.3330 + 461.7562
BANDS = [int(np.argmin(abs(WAVELENGTHS - nm))) for nm in (550, 630, 680, 800)]
REGIONS = ('leaf_mask', 'cln_leaf_mask', 'vein_mask', 'mrib_mask',
           'meso_mask', 'leaf_edge_mask', 'leaf_tip_mask')
COLUMNS = ('ndvi', 'orange_red_contrast', 'r550', 'r680', 'r800')


def measure(cube, mask, legacy=False):
    if cube.ndim != 3 or cube.shape[2] != 364 or cube.shape[:2] != mask.shape:
        raise ValueError('Expected a 364-band cube aligned with a two-dimensional mask')
    if not np.isfinite(mask).all():
        raise ValueError('Nonfinite mask')
    mask = mask > 0
    if not mask.any():
        raise ValueError('Empty mask')
    green, orange, red, nir = [cube[:, :, i][mask].astype(float) for i in BANDS]
    ndvi = (nir - red) / (nir + red + 1e-8)
    denom = 2 * orange if legacy else orange + red
    contrast = (orange - red) / (denom + 1e-8)
    row = np.array([ndvi.mean(), contrast.mean(), green.mean(), red.mean(), nir.mean()])
    if not np.isfinite(row).all():
        raise ValueError('Invalid spectral measurement')
    return row


def table(root, legacy=False, regions=False):
    gt = pd.read_excel(root / 'groundtruth.xlsx')
    if gt.file_name.isna().any() or not gt.file_name.is_unique:
        raise ValueError('Each leaf requires a distinct ID')
    if len(gt) != 40 or gt.treatment.value_counts().to_dict() != {'N1': 20, 'N2': 20}:
        raise ValueError('Expected 20 leaves per treatment')
    rows = []
    for name, treatment in zip(gt.file_name, gt.treatment):
        if not isinstance(name, str) or not name.strip() or '/' in name or chr(92) in name:
            raise ValueError('Expected a file stem')
        with np.load(root / 'raw_data' / (name + '.npz')) as raw, np.load(
                root / 'seg_data' / (name + '.npz')) as seg:
            if 'arr_0' not in raw and len(raw.files) != 1:
                raise ValueError(f'{name}: cannot identify spectral cube')
            cube = raw['arr_0'] if 'arr_0' in raw else raw[raw.files[0]]
            for key in REGIONS if regions else ('leaf_mask',):
                source = 'rib_mask' if key == 'mrib_mask' and key not in seg else key
                if source not in seg:
                    raise ValueError(f'{name}: missing {key}')
                values = measure(cube, seg[source], legacy)
                rows.append([name, treatment, key, *values])
    return pd.DataFrame(rows, columns=['leaf', 'treatment', 'region', *COLUMNS])


def features(root, legacy=False):
    df = table(root, legacy)
    return df[list(COLUMNS)].to_numpy(), (df.treatment == 'N2').to_numpy(dtype=int)


def evaluate(x, y):
    """Fit all four models on identical folds. One row per leaf is required."""
    if x.shape != (40, 5) or y.shape != (40,) or not np.array_equal(np.sort(y), np.repeat([0, 1], 20)):
        raise ValueError('Expected 40 leaf summaries, five features and balanced binary labels')
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    results = []
    for fold, (train, test) in enumerate(folds.split(x, y), 1):
        models = {
            'RF': RandomForestClassifier(n_estimators=200, random_state=42),
            'Logistic': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            'RBF SVM': make_pipeline(StandardScaler(), SVC(kernel='rbf')),
            'PLS-DA': PLSRegression(n_components=3, scale=True)
        }
        for name, model in models.items():
            scores = model.fit(x[train], y[train]).predict(x[test]).ravel()
            prediction = (scores >= .5).astype(int) if name == 'PLS-DA' else scores
            for idx, value in zip(test, prediction):
                results.append((name, fold, idx, y[idx], int(value)))
    return pd.DataFrame(results, columns=['model', 'fold', 'row', 'truth', 'prediction'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--legacy-ratio', action='store_true', help='Use the original batch denominator.')
    parser.add_argument('--region-csv', type=Path, help='Also export seven descriptive regions per leaf.')
    args = parser.parse_args()
    print('Contrast denominator', '2 × orange' if args.legacy_ratio else 'orange + red')
    data = table(args.root, args.legacy_ratio, args.region_csv is not None)
    if args.region_csv:
        data.to_csv(args.region_csv, index=False, mode='x')
    whole = data.loc[data.region == 'leaf_mask']
    out = evaluate(whole[list(COLUMNS)].to_numpy(), (whole.treatment == 'N2').to_numpy(dtype=int))
    scores = out.truth.eq(out.prediction).groupby([out.model, out.fold]).mean().unstack()
    print(scores.assign(mean=scores.mean(axis=1), fold_sd=scores.std(axis=1, ddof=0)))
