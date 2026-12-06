"""Analytic two-token examples for the metric and BF16 transport code."""
import unittest
import numpy as np
from eval import score, arrays

class Metrics(unittest.TestCase):
    def test_kl_direction_top1_and_nll(self):
        t=np.log([[.75,.25],[.25,.75]])
        q=np.log([[.5,.5],[.8,.2]])
        z=score(t,q,[0,1])
        np.testing.assert_allclose(z[:,0],[.75*np.log(1.5)+.25*np.log(.5),.25*np.log(.25/.8)+.75*np.log(.75/.2)])
        np.testing.assert_array_equal(z[:,1],[1,0])
        np.testing.assert_allclose(z[:,2],-np.log([.75,.75]))
        np.testing.assert_allclose(z[:,3],-np.log([.5,.2]))
        np.testing.assert_allclose(score(t,t,[0,1])[:,0],[0,0],atol=1e-15)
    def test_bfloat16_bits(self):
        np.testing.assert_array_equal(arrays(np.array([0x3f80,0xc000],np.uint16)),[1.,-2.])
if __name__=='__main__': unittest.main()
