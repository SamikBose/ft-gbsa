"""Fixed-carbon pilot regressions; stdlib unittest + NumPy, no OpenMM required.

Run: python -m unittest discover -s tests -p test_pilot_models.py -v
Set FT_GBSA_LIBTORCH_EXECUTABLE to test the compiled backend as well.
"""
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from ft_gbsa.backend import export_model, evaluate_model
from ft_gbsa.reference_numpy import components, finite_differences, DEFAULT_SETTINGS

CARBON = dict(radius_mode='fixed', fixed_radius_nm=.170, screening_scale=.72,
              full_engulfment=True)
X = np.array([[0.,0.,0.],[.19,.101,.020],[.385,.091,.251]])
Q = np.array([.36,-.21,.08])
S = np.array([.04,.33,.301])


class TestPilotEquations(unittest.TestCase):
    def test_sigma_independence_with_live_charge_and_geometry(self):
        a = components(X,Q,S,CARBON)
        b = components(X,Q,S[::-1]*3,CARBON)
        np.testing.assert_array_equal(a['cavity_radii_nm'],.170)
        for key in ['correction_kj_mol','polar_kj_mol','sa_kj_mol','born_radii_nm']:
            np.testing.assert_array_equal(a[key],b[key])
        fd = finite_differences(X,Q,S,CARBON)
        np.testing.assert_array_equal(fd['dV_dsigma_kj_mol_nm'],0.)
        self.assertGreater(np.linalg.norm(fd['dV_dq_kj_mol_e']),1e-3)
        self.assertGreater(np.linalg.norm(fd['forces_kj_mol_nm']),1e-3)

    def test_complete_shell_against_independent_radial_quadrature(self):
        # Small i at origin: sphere j encloses i. Integrate covered solid
        # angle fraction times dr/r^2, without using the OBC algebraic form.
        x=np.array([[0.,0.,0.],[.065,0.,0.]])
        sigma=np.array([.040,.36]); q=np.array([.55,-.55])
        old=components(x,q,sigma)
        new=components(x,q,sigma,{'full_engulfment':True})
        oi,oj=old['cavity_radii_nm']-.009
        sj=.8*oj; r=math.hypot(.065,1.e-6)
        self.assertGreater(sj-r,oi)
        z,w=np.polynomial.legendre.leggauss(32)
        lo,hi=sj-r,sj+r
        radius=(hi+lo)/2 + z*(hi-lo)/2
        fraction=(1.-(radius**2+r**2-sj**2)/(2.*radius*r))/2.
        partial=(hi-lo)/2*np.dot(w, fraction/radius**2)
        complete=1./oi-1./lo
        self.assertAlmostEqual(old['descreening_integral_inverse_nm'][0], partial,places=10)
        self.assertAlmostEqual(new['descreening_integral_inverse_nm'][0], partial+complete,places=10)
        # Reverse orientation: small sphere entirely within excluded volume.
        self.assertEqual(new['descreening_integral_inverse_nm'][1],0.)

    def check_exporter(self, backend):
        for opts, mode in [(CARBON,'fixed'),(dict(full_engulfment=True),'sigma')]:
            opts={**DEFAULT_SETTINGS, **opts}
            xyz=X.copy(); xyz[1]=[.03,0.,0.]  # engulfment reachable for unequal radii
            ref=components(xyz,Q,S,opts); fd=finite_differences(xyz,Q,S,opts)
            box=opts.pop('box_lengths_nm')
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'check.pt'
                export_model(p,3,box,opts,backend)
                e,f,dv=evaluate_model(p,xyz,np.stack([Q,np.ones_like(Q),S],1),backend)
            np.testing.assert_allclose(e,ref['correction_kj_mol'],rtol=2e-4,atol=.02)
            np.testing.assert_allclose(f,fd['forces_kj_mol_nm'],rtol=2e-4,atol=.05)
            np.testing.assert_allclose(dv[:,0],fd['dV_dq_kj_mol_e'],rtol=2e-4,atol=.05)
            np.testing.assert_allclose(dv[:,2],fd['dV_dsigma_kj_mol_nm'],rtol=2e-4,atol=.05)
            if mode=='fixed':
                np.testing.assert_array_equal(dv[:,2],0.)
            np.testing.assert_array_equal(dv[:,1],0.)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'No Python torch')
    def test_python_exporter(self):
        self.check_exporter('python')

    @unittest.skipUnless(os.environ.get('FT_GBSA_LIBTORCH_EXECUTABLE'), 'Set FT_GBSA_LIBTORCH_EXECUTABLE')
    def test_libtorch_exporter(self):
        self.check_exporter('libtorch')
