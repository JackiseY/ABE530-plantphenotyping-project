"""Leaf-level reanalysis protocol for the ABE 530 corn dataset.

The archived notebook used two different orange/red denominators.
Make that choice explicit and keep learned transforms inside each fold.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def measure(cube, mask, legacy=False):
    if cube.ndim != 3 or cube.shape[2] != 364 or cube.shape[:2] != mask.shape:
        raise ValueError("Expected a 364-band cube aligned with a two-dimensional mask")
    mask = mask > 0
    if not mask.any():
        raise ValueError("Empty leaf mask")
    wavelengths = (np.arange(364)+50)*1.3330+461.7562
    def band(nm):
        i = np.argmin(abs(wavelengths-nm))
        return cube[:,:,i][mask].astype(float)
    green, orange, red, nir = map(band, (550,630,680,800))
    ndvi = (nir-red)/(nir+red+1e-8)
    ratio = (orange-red)/(orange+(orange if legacy else red)+1e-8)
    row = np.array([ndvi.mean(), ratio.mean(), green.mean(), red.mean(), nir.mean()])
    if not np.isfinite(row).all():
        raise ValueError("Invalid spectral measurement")
    return row

def features(root, legacy):
    gt = pd.read_excel(root/'groundtruth.xlsx')
    if gt.file_name.isna().any() or not gt.file_name.is_unique:
        raise ValueError("Each leaf requires a distinct ID")
    if len(gt)!=40 or gt.treatment.value_counts().to_dict()!={'N1':20,'N2':20}:
        raise ValueError("Expected 20 leaves per treatment")
    rows = []
    for name in gt.file_name:
        if not isinstance(name,str) or '/' in name or '\\' in name:
            raise ValueError('Expected a file stem')
        with np.load(root/'raw_data'/(name+'.npz')) as raw, np.load(root/'seg_data'/(name+'.npz')) as seg:
            rows.append(measure(raw[raw.files[0]],seg['leaf_mask'],legacy))
    return np.stack(rows), (gt.treatment=='N2').to_numpy(dtype=int)

def evaluate(x,y):
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    models = {
        'RF': RandomForestClassifier(n_estimators=200,random_state=42),
        'Logistic': make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),
        'RBF SVM': make_pipeline(StandardScaler(),SVC(kernel='rbf')),
    }
    for name,model in models.items():
        scores = cross_val_score(model,x,y,cv=cv,scoring='accuracy',error_score='raise')
        print(name, scores, 'mean',scores.mean(),'fold SD',scores.std())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--legacy-ratio',action='store_true',help='Use the historical batch denominator 2 × orange.')
    args = parser.parse_args()
    print('Ratio denominator:', '2 × orange' if args.legacy_ratio else 'orange + red')
    evaluate(*features(args.root,args.legacy_ratio))
