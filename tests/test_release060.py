import csv
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openmm as mm
from openmm import app
import pytest

from ft_gbsa.completion import claim_run, mark_complete
from ft_gbsa.integration import GBSAHandle, append_gbsa_reporter
from ft_gbsa.offline import evaluate, main as offline
from ft_gbsa.launch import main as launch


def test_partial_and_complete(tmp_path):
    (tmp_path/'input').mkdir()
    assert claim_run(tmp_path,[5,10])
    with pytest.raises(FileExistsError): claim_run(tmp_path,[5,10])
    with pytest.raises(RuntimeError): mark_complete(tmp_path,[5,10],[5,9])
    assert not (tmp_path/'COMPLETE.json').exists()
    mark_complete(tmp_path,[5,10],[5,10])
    assert not claim_run(tmp_path,[5,10])
    assert json.loads((tmp_path/'COMPLETE.json').read_text())['steps_completed']==15
    with pytest.raises(RuntimeError): claim_run(tmp_path,[5,20])


def test_legacy_dcd_not_skipped(tmp_path):
    (tmp_path/'heating5.dcd').touch()
    with pytest.raises(FileExistsError): claim_run(tmp_path,[10])


@pytest.mark.parametrize('weights',[(1,1,1,1),(2,1,1,1)])
def test_csv_contract(tmp_path,weights):
    system=mm.System()
    for i in range(2): system.addParticle(20)
    f=mm.CustomBondForce('charge_g0+2*sigma_g0+3*epsilon_g0')
    for k in ['charge','sigma','epsilon']:
        name=k+'_g0'; f.addGlobalParameter(name,1); f.addEnergyParameterDerivative(name)
    f.addBond(0,1,[]); f.setForceGroup(31); system.addForce(f)
    sim=app.Simulation(app.Topology(),system,mm.VerletIntegrator(.001),mm.Platform.getPlatformByName('Reference'))
    sim.context.setPositions([[0,0,0],[.2,0,0]])
    h=GBSAHandle('',31,1,1,(2,2,2),weights)
    path=tmp_path/'log.csv'
    append_gbsa_reporter(sim,None,path,2); assert not sim.reporters
    append_gbsa_reporter(sim,h,path,2);sim.step(5)
    with path.open() as out: rows=list(csv.DictReader(out))
    prefix='dV_d' if weights[0]==1 else 'plugin_weighted_dV_d'
    assert list(rows[0])==['step','time_ps','Vcorr_kJ_per_mol',*[prefix+k+'_g0' for k in ('charge','sigma','epsilon')]]
    assert [r['step'] for r in rows]==['2','4']
    assert list(map(float,list(rows[0].values())[2:]))==[6,1,2,3]
    sim.context.setParameter('charge_g0',float('nan'))
    with pytest.raises(FloatingPointError):sim.reporters[0].report(sim,None)
    sim.context.setParameter('charge_g0',1)
    sim.context.setPeriodicBoxVectors(mm.Vec3(3,0,0),mm.Vec3(0,2,0),mm.Vec3(0,0,2))
    with pytest.raises(RuntimeError):sim.reporters[0].report(sim,None)


def test_offline_real_files(tmp_path):
    import mdtraj as md
    import h5py
    t=md.Topology();c=t.add_chain();r=t.add_residue('GST',c)
    for i in range(3):t.add_atom('C'+str(i),md.element.carbon,r)
    x=np.array([[[.1,0,0],[.29,0,0],[.7,0,0]],[[.1,0,0],[.31,0,0],[.7,0,0]]])
    box=[7.9]*3
    tr=md.Trajectory(x,t,unitcell_lengths=[box,box],unitcell_angles=[[90]*3]*2)
    d=tmp_path; tr.save_dcd(str(d/'a.dcd'));tr[0].save_pdb(str(d/'a.pdb'))
    opt=dict(radius_mode='fixed',fixed_radius_nm=.17,screening_scale=.72,full_engulfment=True,alpha=1.)
    (d/'m.json').write_text(json.dumps(dict(model_options=opt,n_ghosts=3,ghost_indices=[0,1,2],box_lengths_nm=box)))
    q=np.array([.5,-.05,-.45]);s=np.ones(3)*.3
    with h5py.File(d/'a.h5','w') as h:
        for i in range(3):
            g=h.create_group('global_variables/'+str(i));g['charge']=[q[i]]*2;g['sigma']=[s[i]]*2
        h['step']=[100,200]
    with (d/'log.csv').open('w') as f:
        f.write('step,Vcorr_kJ_per_mol\n')
        for k,xx in enumerate(x):f.write(f"{100*(k+1)},{evaluate(xx,q,s,opt|dict(box_lengths_nm=box),.2)[0]['Vcorr_kj_mol']}\n")
    args=['--top',str(d/'a.pdb'),'--dcd',str(d/'a.dcd'),'--h5',str(d/'a.h5'),'--metadata',str(d/'m.json')]
    for tag,extra in [('on',['--on-csv',str(d/'log.csv')]),('off',['--counterfactual'])]:
        offline(args+extra+['--out',str(d/tag)])
        with (d/tag/'components.csv').open() as f: rows=list(csv.DictReader(f))
        assert [r['opposite_close_pairs'] for r in rows]==['1','0']
        assert len(rows)==2 and (d/tag/'COMPLETE.json').is_file()
        assert rows[0]['kind']==('applied' if tag=='on' else 'counterfactual')
    (d/'log.csv').write_text('step,Vcorr_kJ_per_mol\n100,9999\n200,9999\n')
    with pytest.raises(ValueError,match='correction mismatch'):
        offline(args+['--on-csv',str(d/'log.csv'),'--out',str(d/'bad')])
    assert not (d/'bad/COMPLETE.json').exists()


def test_runtime_error_exit(monkeypatch):
    def fail(args):raise subprocess.CalledProcessError(17,['example-driver'])
    monkeypatch.setattr('ft_gbsa.launch.jobs',fail)
    with pytest.raises(SystemExit) as e: launch(['run','whatever.cfg'])
    assert e.value.code==1
