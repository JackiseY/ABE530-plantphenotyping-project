"""Synthetic unit checks only. These do not estimate treatment accuracy."""
import unittest
import numpy as np
from leaf_cv import measure

class TestLeaf(unittest.TestCase):
    def test_measurement(self):
        cube = np.zeros((2,3,364))
        cube[0,1,[16,76,114,204]] = [2,4,1,3]
        mask = np.zeros((2,3))
        mask[0,1] = 1
        np.testing.assert_allclose(measure(cube,mask), [.5,.6,2,1,3])
        np.testing.assert_allclose(measure(cube,mask,True), [.5,.375,2,1,3])
        with self.assertRaises(ValueError):
            measure(cube,mask*0)
        with self.assertRaises(ValueError):
            measure(cube[:,:,:100],mask)

    def test_fold_membership(self):
        from leaf_cv import evaluate
        x = np.random.default_rng(8).normal(size=(40,5))
        y = np.tile([0,1],20)
        out = evaluate(x,y)
        self.assertEqual(len(out),160)
        self.assertEqual(out.model.nunique(),4)
        self.assertTrue(out.groupby('row').fold.nunique().eq(1).all())
        self.assertTrue(out.groupby(['row','model']).size().eq(1).all())
        self.assertTrue(out.groupby(['model','fold','truth']).size().eq(4).all())
        with self.assertRaises(ValueError):
            evaluate(np.repeat(x,7,axis=0),np.repeat(y,7))

    def test_anatomical_masks(self):
        import pandas as pd
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from leaf_cv import table, REGIONS, features
        with TemporaryDirectory() as d:
            root = Path(d)
            for folder in ['raw_data','seg_data']:
                (root/folder).mkdir()
            names = ['leaf%d'%i for i in range(40)]
            pd.DataFrame({'file_name': names,'treatment':['N1','N2']*20}).to_excel(
                root/'groundtruth.xlsx',index=False)
            for i,name in enumerate(names):
                cube = np.ones((2,3,364))
                cube[0,0,204]=3
                np.savez(root/'raw_data'/name,cube)
                masks = {k: np.ones((2,3)) for k in REGIONS}
                masks['mrib_mask']=np.array([[1,0,0],[0,0,0]])
                if i==0:
                    masks['rib_mask']=masks.pop('mrib_mask')
                np.savez(root/'seg_data'/name,**masks)
            data = table(root,regions=True)
            self.assertEqual(len(data),280)
            self.assertEqual(features(root)[0].shape,(40,5))
            np.testing.assert_allclose(data.loc[data.region=='mrib_mask','ndvi'],.5)
            del masks['mrib_mask']
            np.savez(root/'seg_data'/names[0],**masks)
            with self.assertRaisesRegex(ValueError,'mrib_mask'):
                table(root,regions=True)

if __name__ == '__main__':
    unittest.main()
