"""Numerical checks of the BCE factorization and both update paths. No label-inference evaluation."""
import unittest
from unittest.mock import patch
import numpy as np
from train import grad_coeff, top_step, bottom_step, LR, forward

class MechanismChecks(unittest.TestCase):
    def setUp(self):
        self.r=np.random.RandomState(42);self.x=self.r.normal(size=(6,4));self.w=(self.r.normal(size=(4,3)),self.r.normal(size=3));self.v=(self.r.normal(size=3),.2);self.ids=np.arange(6);self.y=np.array([0,1,0,1,1,0]);self.h=forward(self.x,self.ids,self.w);self.p=1/(1+np.exp(-(self.h@self.v[0]+self.v[1])))
    def test_two_candidate_vector_gradients(self):
        u=np.array([-.3,.7,1.4,0.,1.,-.8]);v=self.v[0];a=(self.p-self.y)[:,None]*v;b=(self.p-(1-self.y))[:,None]*v
        np.testing.assert_allclose(grad_coeff(self.p,self.y,u)[:,None]*v,a+u[:,None]*(b-a))
    def test_independent_paths_before_batch_average(self):
        a=np.arange(6)*.1;b=np.arange(6)*-.2
        with patch('train.np.random.default_rng') as rng:
            rng.return_value.laplace.side_effect=[a,b];new,cut=top_step(self.h,self.y,self.ids,self.v,1.);self.assertEqual(rng.return_value.laplace.call_count,2)
        ca=grad_coeff(self.p,self.y,a);cb=grad_coeff(self.p,self.y,b)
        np.testing.assert_allclose(cut,ca[:,None]*self.v[0]);np.testing.assert_allclose(new[0],self.v[0]-LR*self.h.T@cb/6);self.assertAlmostEqual(new[1],self.v[1]-LR*cb.mean())
    def test_baseline_against_finite_difference(self):
        _,cut=top_step(self.h,self.y,self.ids,self.v,None);post=bottom_step(self.x,self.ids,self.h,cut,self.w)
        direction=self.r.normal(size=self.w[0].shape);d=1e-6
        def loss(w):
            z=forward(self.x,self.ids,(w,self.w[1]))@self.v[0]+self.v[1];return np.mean(np.logaddexp(0,z)-self.y*z)
        fd=(loss(self.w[0]+d*direction)-loss(self.w[0]-d*direction))/(2*d)
        self.assertAlmostEqual(fd,np.sum((self.w[0]-post[0])*direction/LR),places=7)
if __name__=='__main__': unittest.main(verbosity=2)
