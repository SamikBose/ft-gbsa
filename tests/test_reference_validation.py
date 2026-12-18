"""Synthetic equation and saved-frame checks, not a compiled-plugin MD test."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ft_gbsa.model import GhostGBSAReference
from ft_gbsa.reference_numpy import components, finite_differences
from ft_gbsa.validation import check_frame



def configuration():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(6, 3))*.24
    q = rng.normal(size=6)*.15
    q -= q.mean()
    s = rng.uniform(.22, .38, 6)
    settings = {'alpha': .7, 'box_lengths_nm': [7.9]*3,
                'surface_coefficient_kj_mol_nm2': 2.25936}
    return x, q, s, settings


@pytest.mark.parametrize('kappa', [0, .2])
def test_independent_loop_equations_and_all_gradients(kappa):
    x, q, s, settings = configuration()
    settings['kappa_nm_inv'] = kappa
    ref = components(x, q, s, settings)
    fd = finite_differences(x, q, s, settings)
    model = GhostGBSAReference(n_ghosts=len(q), **settings)
    xt, qt, st = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (x,q,s)]
    polar, sa, born, _ = model.energy_components(xt, qt, st)
    energy = -model.alpha*(polar+sa)
    dx, dq, ds = torch.autograd.grad(energy, (xt,qt,st))
    np.testing.assert_allclose([float(polar.detach()), float(sa.detach())],
        [ref['polar_kj_mol'], ref['sa_kj_mol']], rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(born.detach(), ref['born_radii_nm'], rtol=1e-10, atol=1e-10)
    for actual, expected in [(dx,fd['dV_dx_kj_mol_nm']), (dq,fd['dV_dq_kj_mol_e']),
                              (ds,fd['dV_dsigma_kj_mol_nm'])]:
        np.testing.assert_allclose(actual.detach(), expected, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(dq.detach(), ref['dV_dq_kj_mol_e'], rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize('weights', [None, [2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 2.0, 1.0]])
def test_saved_frame_checks_detect_corruption(tmp_path, weights):
    x, q, s, settings = configuration()
    model = torch.jit.script(GhostGBSAReference(n_ghosts=len(q), **settings))
    xa = torch.tensor(x*10, dtype=torch.float32, requires_grad=True)
    attrs = torch.tensor(np.column_stack([q,np.ones(len(q))*.5,s]), dtype=torch.float32, requires_grad=True)
    e = model.forward_scale(xa,attrs,torch.zeros(len(q),dtype=torch.int64),torch.zeros(1))
    dx, da = torch.autograd.grad(e,(xa,attrs))
    # Emulated plugin outputs exercise the checker; never reported as live MD.
    saved = dict(positions_nm=x,charge_e=q,sigma_nm=s,epsilon_kj_mol=np.ones(len(q))*.5,
        plugin_correction_kj_mol=float(e.detach()),plugin_forces_kj_mol_nm=-10*dx.detach().numpy(),
        plugin_dV_dq=da.detach().numpy()[:,0],plugin_dV_dsigma=da.detach().numpy()[:,2],
        plugin_dV_depsilon=da.detach().numpy()[:,1],step=1,time_ps=.002,
        settings_json=json.dumps(settings))
    if weights is not None:
        saved['signal_force_weights'] = np.asarray(weights)
        saved['plugin_dV_dq'] = saved['plugin_dV_dq'] * weights[0]
        saved['plugin_dV_dsigma'] = saved['plugin_dV_dsigma'] * weights[2]
    path=tmp_path/'frame.npz'
    np.savez(path,**saved)
    assert check_frame(path)['passed']
    saved['plugin_correction_kj_mol'] += 1
    np.savez(path,**saved)
    with pytest.raises(AssertionError,match='plugin energy'):
        check_frame(path)
    saved['plugin_correction_kj_mol'] -= 1
    saved['plugin_dV_dq'][0] += 1
    np.savez(path,**saved)
    with pytest.raises(AssertionError,match='plugin charge derivatives'):
        check_frame(path)
