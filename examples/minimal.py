"""Run after installation: python examples/minimal.py (NumPy only)."""
from ft_gbsa.reference_numpy import components, finite_differences
import numpy as np

x = np.array([[0,0,0], [0.19,0,0], [0.55,0,0]])  # nm
q = np.array([0.5,-0.05,-0.45])  # e
sigma = np.full(3, 0.30)  # nm
for mode in ('fixed', 'sigma'):
    settings = dict(radius_mode=mode, fixed_radius_nm=0.170, screening_scale=0.72,
                    full_engulfment=True, box_lengths_nm=[7.9]*3, alpha=1.0)
    r = components(x, q, sigma, settings)
    d = finite_differences(x, q, sigma, settings)
    print(mode, {k:r[k] for k in ('polar_kj_mol','sa_kj_mol','correction_kj_mol',
                                  'born_radii_nm','cavity_radii_nm')})
    print('dV/dq:', d['dV_dq_kj_mol_e'], 'dV/dsigma:', d['dV_dsigma_kj_mol_nm'])
