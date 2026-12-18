"""Test real subprocess arguments and queued config isolation without a cluster."""
import configparser
from pathlib import Path
import shlex
import subprocess
import pytest
from ft_gbsa.launch import main


def setup_inputs(tmp_path):
    example = Path(__file__).parents[1]/'examples/4onm'
    cfg = configparser.ConfigParser()
    cfg.read(example/'on.cfg')
    cfg['paths'].update(inputs_path='.',output_base_folder='out')
    cfg['run'].update(driver='mock driver.py',model_path='fake model.pt')
    for f in ['fake model.pt',*[cfg['inputs'][k] for k in
              ('psf_name','pdb_name','rst_name','toppar_str_name')]]:
        (tmp_path/f).touch()
    (tmp_path/'mock driver.py').write_text(
        'import sys,os,pathlib\nassert pathlib.Path(sys.argv[2]).exists()\n'
        'pathlib.Path("received").write_text("|".join(sys.argv[1:]+[os.environ["FT_GBSA_VALIDATE"]]))')
    cfg.remove_section('gbsa_reference')
    with (tmp_path/'main.cfg').open('w') as f:
        cfg.write(f)
    (tmp_path/'solv.cfg').write_text('[gbsa_reference]\nenabled=yes\nbackend=python\nalpha=0.7\n')
    return str(tmp_path/'main.cfg')


def test_local_and_validation(tmp_path):
    cfg = setup_inputs(tmp_path)
    main(['plan',cfg])
    assert not (tmp_path/'out').exists()
    main(['run',cfg,'--replica','2'])
    out = tmp_path/'out'
    assert (out/'carbon_on/run2/input/received').read_text().endswith('|carbon_on|1.0|0')
    main(['run',cfg,'--validate','--solv',str(tmp_path/'solv.cfg')])
    work = out/'carbon_on_validation/run0/input'
    assert (work/'received').read_text().endswith('|carbon_on_validation|1.0|1')
    assert 'alpha = 0.7' in (work/'resolved.cfg').read_text()
    with pytest.raises(SystemExit):
        main(['run',cfg,'--replica','2'])


def test_queued_jobs(tmp_path,monkeypatch):
    cfg = setup_inputs(tmp_path)
    calls = []
    monkeypatch.setattr(subprocess,'run',lambda cmd,**kw:calls.append((cmd,kw)))
    main(['submit',cfg,'--solv',str(tmp_path/'solv.cfg')])
    (tmp_path/'solv.cfg').write_text('changed')
    assert len(calls)==5
    for i,(cmd,kw) in enumerate(calls):
        assert cmd[0]=='sbatch' and '--export=ALL' in cmd
        args = shlex.split(cmd[-1])
        assert args[3]==str(i) and args[5].endswith('fake model.pt')
        assert 'alpha = 0.7' in (kw['cwd']/args[4]).read_text()


def test_old_driver_rejected_for_gbsa(tmp_path):
    cfg = Path(setup_inputs(tmp_path))
    cfg.write_text(cfg.read_text().replace('mock driver.py','anchor_before.py'))
    with pytest.raises(SystemExit):
        main(['plan',str(cfg),'--solv',str(tmp_path/'solv.cfg')])
