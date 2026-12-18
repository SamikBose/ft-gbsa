"""Exercise both serialized modules with the argument types used by mlforce_ft."""
import os
import configparser
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
import torch
from types import SimpleNamespace
from ft_gbsa.integration import add_gbsa_reference_force


@pytest.mark.parametrize("backend", ["python", "libtorch"])
def test_saved_carbon_interface(tmp_path, backend):
    """Reload the actual example export, vary both inputs and differentiate it."""
    if backend == "libtorch" and not os.getenv("FT_GBSA_LIBTORCH_EXECUTABLE"):
        pytest.skip("Build native helper first")
    cfg = configparser.ConfigParser()
    cfg.read(Path(__file__).parents[1]/"examples/carbon.cfg")
    cfg["gbsa_reference"]["backend"] = backend
    system = mm.System()
    for _ in range(2):
        system.addParticle(12)
    attrs = dict(charge=[0.,0.], epsilon=[1.,1.], sigma=[.3,.3])
    attrs["lambda"] = [1.,1.]
    stub = SimpleNamespace(vectori=list, vectord=list,
                           PyTorchForceE2E=lambda **kw: mm.CustomExternalForce("0"))
    handle = add_gbsa_reference_force(system,[0,1],attrs,cfg,tmp_path,
                                      mlforce_module=stub,signal_force_weights=[1]*4)
    model = torch.jit.load(handle.model_path)
    batch, tim = torch.zeros(2,dtype=torch.long), torch.zeros(1)
    energies = []
    for d, q in [(3.,.2),(4.,.2),(4.,.4)]:
        x = torch.tensor([[0.,0.,0.],[d,0.,0.]],requires_grad=True)
        s = torch.tensor([[q,.4,.3],[-q,.4,.3]],requires_grad=True)
        v = model.forward_scale(x,s,batch,tim)
        assert v.ndim == 0 and v.dtype == torch.float32
        gx, gs = torch.autograd.grad(v,(x,s))
        assert torch.isfinite(gx).all() and torch.isfinite(gs).all()
        assert gx.abs().sum()>0 and gs[:,0].abs().sum()>0
        assert torch.count_nonzero(gs[:,1:]) == 0
        gp, ga, born, a = model.energy_components(x*.1,s[:,0],s[:,2])
        np.testing.assert_allclose(a.detach(),.170)
        np.testing.assert_allclose(v.item(),-(gp+ga).item(),rtol=1e-6)
        energies.append(v.item())
    assert len(set(energies)) == 3
