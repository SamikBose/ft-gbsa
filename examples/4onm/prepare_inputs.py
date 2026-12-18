"""Stage a matching equilibrated CHARMM-GUI 4ONM setup in a fresh directory."""

import argparse
from pathlib import Path
import shutil
import tempfile


def prepare(cg, dest, restart="step4_equilibration.rst"):
    """Copy the PSF, PDB, OpenMM State and CHARMM streams without changing the inputs."""
    if Path(restart).name != restart:
        raise ValueError("Supply the restart filename inside openmm/")
    omm = cg / "openmm"
    files = ["step3_input.psf", "step3_input.pdb", "toppar.str", restart]
    for name in files:
        if not (omm / name).is_file():
            raise FileNotFoundError(omm / name)
    text = (omm / "toppar.str").read_text()
    if dest.exists():
        raise FileExistsError(dest)
    toppar = cg / "toppar" if (cg / "toppar").is_dir() else omm / "toppar"
    if not toppar.is_dir():
        raise FileNotFoundError(toppar)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "inputs"
        shutil.copytree(toppar, stage / "toppar")
        for name in files:
            if name != "toppar.str":
                shutil.copy2(omm / name, stage / name)
        (stage / "toppar.str").write_text(text.replace("../toppar/", "toppar/"))
        stage.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("charmm_gui", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--restart", default="step4_equilibration.rst")
    a = p.parse_args()
    prepare(a.charmm_gui, a.destination, a.restart)
