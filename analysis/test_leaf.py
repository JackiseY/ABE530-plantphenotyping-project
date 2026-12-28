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

if __name__ == '__main__':
    unittest.main()
