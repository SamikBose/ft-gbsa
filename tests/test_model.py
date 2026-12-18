import math
from pathlib import Path
import numpy as np
import pytest
import torch
import openmm as mm
from openmm import unit
from openmm.app.internal.customgbforces import GBSAOBC2Force
from ft_gbsa.model import GhostGBSAReference


def sample(n=6):
    rng=np.random.default_rng(741)
    x=rng.normal(size=(n,3))*0.4
    q=rng.normal(size=n)*0.2
    if n>1: q-=q.mean()
    s=rng.uniform(0.22,0.38,n)
    return [torch.tensor(a,dtype=torch.float64) for a in (x,q,s)]


def scalar(model,x,q,s):
    p,np_,_,_=model.energy_components(x,q,s)
    return -model.alpha*(p+np_)


@pytest.mark.parametrize('n',[1,6,25])
@pytest.mark.parametrize('kappa',[0.0,0.2])
@pytest.mark.parametrize("mode,screen,engulf", [("sigma",0.8,False), ("fixed",0.72,True)])
def test_openmm_obc2_energy_and_coordinate_forces(n,kappa,mode,screen,engulf):
    x,q,s=sample(n); x.requires_grad_()
    model=GhostGBSAReference(n_ghosts=n,kappa_nm_inv=kappa,radius_mode=mode,screening_scale=screen,full_engulfment=engulf)
    p,sa,_,r=model.energy_components(x,q,s)
    energy=scalar(model,x,q,s)
    f=-torch.autograd.grad(energy,x)[0].detach().numpy()
    sys=mm.System()
    gb=GBSAOBC2Force(solventDielectric=78.5,soluteDielectric=1,SA='ACE',kappa=kappa)
    radii = ([0.170]*n if mode == "fixed" else (0.5612310241546865*s).tolist())
    for qi,ri in zip(q.tolist(),radii):
        sys.addParticle(20); gb.addParticle([qi,ri,screen])
    gb.finalize(); sys.addForce(gb)
    integ=mm.VerletIntegrator(0.001)
    ctx=mm.Context(sys,integ,mm.Platform.getPlatformByName('Reference'))
    ctx.setPositions(x.detach().numpy()*unit.nanometer)
    state=ctx.getState(getEnergy=True,getForces=True)
    e_ref=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_ref=state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    assert float(p+sa)==pytest.approx(e_ref,rel=2e-7,abs=2e-7)
    np.testing.assert_allclose(f,-model.alpha*f_ref,rtol=2e-5,atol=2e-5)


@pytest.mark.parametrize('variable',[0,1,2])
def test_finite_difference_position_charge_sigma(variable):
    args=sample(); args[variable].requires_grad_()
    model=GhostGBSAReference(n_ghosts=6)
    g=torch.autograd.grad(scalar(model,*args),args[variable])[0]
    idx=(2,1) if variable==0 else (2,)
    h=1e-6
    plus=[a.detach().clone() for a in args]; minus=[a.detach().clone() for a in args]
    plus[variable][idx]+=h; minus[variable][idx]-=h
    fd=(scalar(model,*plus)-scalar(model,*minus))/(2*h)
    assert float(g[idx])==pytest.approx(float(fd),rel=2e-5,abs=2e-5)


def test_invariance_and_conservation():
    x,q,s=sample(); model=GhostGBSAReference(n_ghosts=6)
    base=scalar(model,x,q,s)
    angle=0.51
    rot=torch.tensor([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]],dtype=x.dtype)
    assert scalar(model,x@rot,q,s)==pytest.approx(float(base),rel=1e-10)
    assert scalar(model,x+3.0,q,s)==pytest.approx(float(base),rel=1e-10)
    perm=torch.tensor([3,1,5,0,2,4])
    assert scalar(model,x[perm],q[perm],s[perm])==pytest.approx(float(base),rel=1e-10)
    x.requires_grad_(); grad=torch.autograd.grad(scalar(model,x,q,s),x)[0]
    torch.testing.assert_close(grad.sum(dim=0),torch.zeros(3,dtype=x.dtype),atol=1e-9,rtol=0)
    wrapped=x.detach().clone(); wrapped[0]+=torch.tensor([7.9,0,0],dtype=x.dtype)
    assert scalar(model,wrapped,q,s)==pytest.approx(float(base),rel=1e-10)


def test_finite_overlap_and_zero_alpha():
    x,q,s=sample(); x[:2]=0; x.requires_grad_(); q.requires_grad_();s.requires_grad_()
    model=GhostGBSAReference(n_ghosts=6)
    e=scalar(model,x,q,s)
    assert torch.isfinite(e)
    for g in torch.autograd.grad(e,(x,q,s)):
        assert torch.isfinite(g).all()
    zero=GhostGBSAReference(n_ghosts=6,alpha=0)
    assert float(scalar(zero,x,q,s))==0
    for g in torch.autograd.grad(scalar(zero,x,q,s),(x,q,s)):
        assert torch.count_nonzero(g)==0


def test_plugin_contract_torchscript_and_epsilon_derivative(tmp_path):
    x,q,s=sample(); model=GhostGBSAReference(n_ghosts=6)
    script=torch.jit.script(model)
    target=tmp_path/'model.pt';script.save(str(target));loaded=torch.jit.load(str(target))
    x_a=(10*x).float().requires_grad_()
    signals=torch.stack((q,torch.ones_like(q)*.5,s),dim=1).float().requires_grad_()
    batch=torch.zeros(6,dtype=torch.long);tim=torch.zeros(1)
    e=loaded.forward_scale(x_a,signals,batch,tim).sum()
    assert float(e)==pytest.approx(float(scalar(model,x,q,s)),rel=1e-6)
    gx,ga=torch.autograd.grad(e,(x_a,signals))
    assert torch.isfinite(gx).all() and torch.isfinite(ga).all()
    assert torch.count_nonzero(ga[:,1])==0
