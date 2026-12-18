import configparser
from types import SimpleNamespace
import numpy as np
import pytest
import openmm as mm
from ft_gbsa.integration import add_gbsa_reference_force,remove_force_by_name,FORCE_NAME,PARAMETER_FORCE_NAME


def setup():
    system=mm.System()
    for _ in range(5):system.addParticle(20)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(7.9,0,0),mm.Vec3(0,7.9,0),mm.Vec3(0,0,7.9))
    attrs=dict(charge=np.array([.1,-.1]),sigma=np.array([.3,.3]),epsilon=np.array([.5,.5]),**{'lambda':np.ones(2)})
    config=configparser.ConfigParser();config.read_string('[params]\nsignal_force_weights=1 1 1 1\n[gbsa_reference]\nenabled=yes\nalpha=0.5\n')
    calls=[]
    def create(**kwargs):
        calls.append(kwargs);return mm.CustomExternalForce('0')
    plugin=SimpleNamespace(PyTorchForceE2E=create,vectori=list,vectord=list)
    return system,attrs,config,plugin,calls


def test_registry_context_rebuild_and_plugin_arguments(tmp_path):
    sys,a,c,p,calls=setup()
    h=add_gbsa_reference_force(sys,[3,4],a,c,tmp_path,mlforce_module=p)
    assert h.group==31 and h.alpha==.5
    k=calls[0]
    assert k['particleIndices']==[3,4] and k['signalForceWeights']==[1]*4
    assert k['scale']==1 and k['useLambda'] is False and k['useTime'] is True
    assert k['useAngstroms'] is True and k['useEdges'] is False
    assert [f.getName() for f in sys.getForces()]==[PARAMETER_FORCE_NAME,FORCE_NAME]
    for _ in range(2):
        integ=mm.VerletIntegrator(.001)
        context=mm.Context(sys,integ,mm.Platform.getPlatformByName('Reference'))
        context.setPositions(np.zeros((5,3)))
        d=dict(context.getState(getEnergy=True,getParameterDerivatives=True).getEnergyParameterDerivatives())
        assert set(d)=={f'{name}_g{i}' for name in a for i in range(2)}
        assert context.getParameter('charge_g0')==.1
        del context,integ


@pytest.mark.parametrize('failure',['barostat','lambda','ghosts','radius','group','future_group','unknown'])
def test_invalid_runtime_config_rejected(tmp_path,failure):
    sys,a,c,p,_=setup();kwargs={};ghosts=[3,4]
    if failure=='barostat':kwargs['barostat_type']='isotropic'
    if failure=='lambda':kwargs['lambda_bounds']=((0,1),(1,1))
    if failure=='ghosts':ghosts=[2,4]
    if failure=='radius':c.set('gbsa_reference','radius_sigma_scale','.01')
    if failure=='group':f=mm.CustomExternalForce('0');f.setForceGroup(31);sys.addForce(f)
    if failure=='future_group':c.add_section('forces');c.set('forces','mlforce_group','31')
    if failure=='unknown':c.set('gbsa_reference','alphaa','1')
    with pytest.raises(ValueError):add_gbsa_reference_force(sys,ghosts,a,c,tmp_path,mlforce_module=p,**kwargs)
    assert not any(f.getName()==FORCE_NAME for f in sys.getForces())


def test_disabled_and_name_removal(tmp_path):
    sys,a,c,p,calls=setup();c.set('gbsa_reference','enabled','no')
    assert add_gbsa_reference_force(sys,[3,4],a,c,tmp_path,mlforce_module=p) is None
    assert not calls and sys.getNumForces()==0
    for name in ['a','b','c']:
        force=mm.CustomExternalForce('0');force.setName(name);sys.addForce(force)
    assert remove_force_by_name(sys,'a')
    assert remove_force_by_name(sys,'c')
    assert sys.getForce(0).getName()=='b'


def test_driver_weights_and_runtime_dimensions(tmp_path):
    import json
    import torch
    sys,a,c,p,calls=setup()
    sys.setDefaultPeriodicBoxVectors(mm.Vec3(6,0,0),mm.Vec3(0,7,0),mm.Vec3(0,0,8))
    weights=[2,3,4,5]
    h=add_gbsa_reference_force(sys,[3,4],a,c,tmp_path,mlforce_module=p,
                             signal_force_weights=weights)
    assert calls[0]['signalForceWeights']==weights
    assert h.n_ghosts==2 and h.box_lengths_nm==(6,7,8)
    assert h.signal_force_weights==tuple(weights)
    model=torch.jit.load(h.model_path)
    np.testing.assert_allclose(model.box_nm.numpy(),[6,7,8])
    metadata=json.loads((tmp_path/'gbsa_reference_metadata.json').read_text())
    assert metadata['signal_force_weights']==weights


@pytest.mark.parametrize('value',['1 2 3','1 nan 1 1','1 -1 1 1'])
def test_invalid_signal_weights_rejected(tmp_path,value):
    sys,a,c,p,calls=setup()
    c.set('params','signal_force_weights',value)
    with pytest.raises(ValueError,match='signal_force_weights'):
        add_gbsa_reference_force(sys,[3,4],a,c,tmp_path,mlforce_module=p)
    assert not calls


def test_inherited_vs_explicit_unknown(tmp_path):
    sys,a,c,p,_=setup()
    c['DEFAULT']['site']='Markov'
    add_gbsa_reference_force(sys,[3,4],a,c,tmp_path,mlforce_module=p)
    c['gbsa_reference']['site']='Markov'
    with pytest.raises(ValueError,match='Unknown'):
        add_gbsa_reference_force(sys,[3,4],a,c,tmp_path,mlforce_module=p)


def test_validation_summary_and_unmodified_csv(tmp_path,monkeypatch):
    import csv
    import json
    from openmm import app
    from ft_gbsa.validation import run_validation_if_requested
    sys,a,c,p,_=setup()
    c.set('gbsa_reference','alpha','0')  # analytic zero, matches our stand-in
    handle=add_gbsa_reference_force(sys,[3,4],a,c,tmp_path,mlforce_module=p)
    sim=app.Simulation(app.Topology(),sys,mm.VerletIntegrator(.001),mm.Platform.getPlatformByName('Reference'))
    sim.context.setPositions([[i*.2,0,0] for i in range(5)])
    monkeypatch.setenv('FT_GBSA_VALIDATE','1')
    monkeypatch.setenv('FT_GBSA_VALIDATE_STAGE','5')
    with pytest.raises(SystemExit) as stop:run_validation_if_requested(sim,handle,tmp_path,5)
    assert stop.value.code==0
    folder=tmp_path/'gbsa_validation_stage5'
    out=json.loads((folder/'PASS.json').read_text())
    assert out['frames']==10 and out['passed']
    assert out['worst_errors']['plugin energy']['absolute']=={'frame':1,'step':1,'value':0.}
    with (folder/'comparison.csv').open() as f:
        rows=list(csv.DictReader(f)); assert len(rows)==10 and 'worst_errors' not in rows[0]
