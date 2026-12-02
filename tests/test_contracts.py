"""Numerical and provenance checks for the portable training path."""
import unittest
import math
import numpy as np
import torch
from datasets.dataset import TrainingStandardizer
from models.bicrosssurv import BiCrossSurv
from models.losses import cox_partial_likelihood

class Contracts(unittest.TestCase):
    def test_breslow_ties(self):
        # Two events at the same time share the same three-person risk set.
        risk = torch.zeros(3, requires_grad=True)
        loss = cox_partial_likelihood(risk, torch.tensor([1.,1.,2.]), torch.tensor([1.,1.,0.]))
        self.assertAlmostEqual(float(loss.detach()), math.log(3), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(risk.grad).all())

    def test_training_statistics_frozen(self):
        scaler = TrainingStandardizer().fit([[1., float('nan')], [3., 4.]])
        before = scaler.state()
        result = scaler.transform([[1000., float('nan')]])
        self.assertEqual(before, scaler.state())
        np.testing.assert_allclose(result, [[998., 0.]])

    def test_padding_invariance(self):
        torch.manual_seed(42)
        model = BiCrossSurv(4, 2, 3, [1, 2], d_model=8, n_heads=2, dropout=0).eval()
        patches, cli, cell = torch.randn(1,3,4), torch.randn(1,2), torch.randn(1,3)
        with torch.no_grad():
            a = model(patches,cli,cell,[(0,1),(1,3)],torch.ones(1,3,dtype=torch.bool))[0]
            padded = torch.cat([patches, torch.randn(1,2,4)*100],dim=1)
            b = model(padded,cli,cell,[(0,1),(1,3)],torch.tensor([[True,True,True,False,False]]))[0]
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)

if __name__ == '__main__':
    unittest.main()
