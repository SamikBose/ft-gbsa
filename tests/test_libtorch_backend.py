"""Native LibTorch checks; no Python torch import and no compiled-plugin claim.

Set FT_GBSA_LIBTORCH_EXECUTABLE to the built executable before running this file.
The adapter test uses a mock plugin force; actual CUDA tests run on the cluster.
"""
import builtins
import configparser
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from ft_gbsa.backend import export_model, evaluate_model
from ft_gbsa.reference_numpy import DEFAULT_SETTINGS, components, finite_differences

EXE = os.environ.get('FT_GBSA_LIBTORCH_EXECUTABLE')
pytestmark = pytest.mark.skipif(not EXE, reason='Build native executable and set FT_GBSA_LIBTORCH_EXECUTABLE')


@pytest.fixture(autouse=True)
def no_python_torch(monkeypatch):
    """Fail if any exercised native path tries to import Python torch."""
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise AssertionError('Native backend attempted a Python torch import')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)


def sample(n, alpha=0.7, kappa=0.0):
    """Generate a deterministic candidate away from finite-difference switches."""
    rng = np.random.default_rng(131)
    x = rng.normal(size=(n,3))*.24 + 2
    q = rng.normal(size=n)*.15
    s = rng.uniform(.22,.38,n)
    signals = np.column_stack((q, np.full(n,.5), s))
    settings = dict(DEFAULT_SETTINGS, alpha=alpha, kappa_nm_inv=kappa)
    return x, signals, settings


def native(tmp_path, x, signals, settings):
    """Export and evaluate a fresh module with complete run-specific settings."""
    path = tmp_path/'model.pt'
    options = {k:v for k,v in settings.items() if k!='box_lengths_nm'}
    metadata = export_model(path,len(x),settings['box_lengths_nm'],options,'libtorch',EXE)
    result = evaluate_model(path,x,signals,'libtorch',EXE)
    return path, metadata, result


@pytest.mark.parametrize('n,alpha,kappa',[(1,.7,0),(6,.7,0),(6,.7,.2),(6,0,0),(25,1,0)])
def test_native_equations_and_all_gradients(tmp_path,n,alpha,kappa):
    x,s,settings=sample(n,alpha,kappa)
    path,meta,(energy,forces,derivatives)=native(tmp_path,x,s,settings)
    assert meta['backend']=='libtorch' and meta['tensor_device']=='cpu'
    assert path.is_file()
    ref=components(x,s[:,0],s[:,2],settings)
    fd=finite_differences(x,s[:,0],s[:,2],settings)
    np.testing.assert_allclose(energy,ref['correction_kj_mol'],rtol=2e-4,atol=.02)
    np.testing.assert_allclose(forces,fd['forces_kj_mol_nm'],rtol=2e-4,atol=.05)
    np.testing.assert_allclose(derivatives[:,0],fd['dV_dq_kj_mol_e'],rtol=2e-4,atol=.05)
    np.testing.assert_allclose(derivatives[:,2],fd['dV_dsigma_kj_mol_nm'],rtol=2e-4,atol=.05)
    np.testing.assert_array_equal(derivatives[:,1],0)
    # Reload/evaluate with a particle shifted by one periodic cell.
    shifted=x.copy();shifted[0,0]+=settings['box_lengths_nm'][0]
    shifted_energy,_,_=evaluate_model(path,shifted,s,'libtorch',EXE)
    np.testing.assert_allclose(shifted_energy,energy,rtol=2e-4,atol=.02)


@pytest.mark.parametrize('weights',[[1,1,1,1],[2,3,4,5],[0,1,2,1]])
def test_native_saved_frame_checker_and_corruption(tmp_path,weights):
    from ft_gbsa.validation import check_frame
    x,s,settings=sample(6)
    _,_,(energy,forces,derivatives)=native(tmp_path,x,s,settings)
    # Synthetic outputs test validation plumbing; these are not MD captures.
    data=dict(positions_nm=x,charge_e=s[:,0],epsilon_kj_mol=s[:,1],sigma_nm=s[:,2],
              plugin_correction_kj_mol=energy,plugin_forces_kj_mol_nm=forces,
              plugin_dV_dq=weights[0]*derivatives[:,0],plugin_dV_dsigma=weights[2]*derivatives[:,2],
              plugin_dV_depsilon=derivatives[:,1],signal_force_weights=np.array(weights),
              step=1,time_ps=.002,settings_json=json.dumps(settings),
              backend='libtorch',libtorch_executable=EXE)
    path=tmp_path/'frame.npz';np.savez(path,**data)
    assert check_frame(path)['passed']
    data['plugin_dV_dq'][0]+=1
    np.savez(path,**data)
    with pytest.raises(AssertionError,match='plugin charge derivatives'):
        check_frame(path)


def test_native_adapter_registration_and_config(tmp_path):
    import openmm as mm
    from ft_gbsa.integration import add_gbsa_reference_force
    system=mm.System()
    for _ in range(5):system.addParticle(20)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(6,0,0),mm.Vec3(0,7,0),mm.Vec3(0,0,8))
    attrs=dict(charge=np.array([.1,-.1]),sigma=np.array([.3,.3]),epsilon=np.array([.5,.5]),**{'lambda':np.ones(2)})
    config=configparser.ConfigParser()
    config.read_string('[params]\nsignal_force_weights=2 3 4 5\n[gbsa_reference]\nenabled=yes\nbackend=libtorch\n')
    config.set('gbsa_reference','libtorch_executable',EXE)
    calls=[]
    def create(**kwargs):
        calls.append(kwargs)
        return mm.CustomExternalForce('0')
    plugin=SimpleNamespace(PyTorchForceE2E=create,vectori=list,vectord=list)
    h=add_gbsa_reference_force(system,[3,4],attrs,config,tmp_path,mlforce_module=plugin)
    assert h.n_ghosts==2 and h.box_lengths_nm==(6,7,8)
    assert calls[0]['signalForceWeights']==[2,3,4,5]
    meta=json.loads((tmp_path/'gbsa_reference_metadata.json').read_text())
    assert meta['backend']=='libtorch'
    assert meta['libtorch_executable']==EXE
    integrator=mm.VerletIntegrator(.001)
    context=mm.Context(system,integrator,mm.Platform.getPlatformByName('Reference'))
    context.setPositions(np.zeros((5,3)))
    deriv=context.getState(getEnergy=True,getParameterDerivatives=True).getEnergyParameterDerivatives()
    assert len(deriv)==8
    del context,integrator


def test_native_domain_failure(tmp_path):
    x,s,settings=sample(2)
    path,_,_=native(tmp_path,x,s,settings)
    s[:,2]=.001
    with pytest.raises(RuntimeError,match='cavity radius'):
        evaluate_model(path,x,s,'libtorch',EXE)


def test_native_no_silent_fallback(tmp_path):
    x,s,settings=sample(2)
    options={k:v for k,v in settings.items() if k!='box_lengths_nm'}
    with pytest.raises(FileNotFoundError,match='Cannot find'):
        export_model(tmp_path/'bad.pt',2,[7.9]*3,options,'libtorch','/missing/ft_gbsa_libtorch')
    assert not (tmp_path/'bad.pt').exists()
