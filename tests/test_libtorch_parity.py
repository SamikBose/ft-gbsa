"""Optional developer parity test between native and Python model exporters."""
import os
import numpy as np
import pytest
pytest.importorskip('torch')
from ft_gbsa.backend import export_model,evaluate_model
from ft_gbsa.reference_numpy import DEFAULT_SETTINGS


@pytest.mark.skipif(not os.environ.get('FT_GBSA_LIBTORCH_EXECUTABLE'), reason='No native builder')
@pytest.mark.parametrize('n',[1,6,25])
def test_python_native_export_parity(tmp_path,n):
    """Compare saved-module outputs and all gradients at identical input precision."""
    rng=np.random.default_rng(42)
    x=rng.normal(size=(n,3))*.3+2
    signals=np.column_stack((rng.normal(size=n)*.15,np.ones(n)*.5,rng.uniform(.22,.38,n)))
    settings=dict(DEFAULT_SETTINGS,alpha=.4,kappa_nm_inv=.2)
    box=settings.pop('box_lengths_nm')
    outputs=[]
    for backend in ['python','libtorch']:
        path=tmp_path/f'{backend}.pt'
        export_model(path,n,box,settings,backend)
        outputs.append(evaluate_model(path,x,signals,backend))
    for a,b in zip(*outputs):
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6)
