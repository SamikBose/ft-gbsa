## 1 · Decide what defines the pocket

A new protein does not require a new GBSA model. GBSA uses only the current ghost positions and attributes. The **driver**, however, must know where to put the ghosts and what should keep them there. The shipped 4ONM driver checks for CYS 87 SG by identity, reselects after water deletion, and links that atom to ghost 0 with a two-particle continuity force. Changing only a residue number in the cfg cannot turn this into a generic binding-site driver.

This worked example prepares a **noncovalent pocket**: ghost–ghost continuity and pocket restraint stay active; the protein–ghost tether is absent. For a different tethered system, keep the tether, choose a unique chain/residue/atom using the prepared topology, and change the identity checks and post-deletion indexing as appropriate. Do not infer covalent chemistry from a proximity restraint. For a production-quality FT driver you already trust, the smaller port is to retain it and apply the GBSA hooks from the comparison guide.

## 2 · Start with a consistent equilibrated CHARMM-GUI system

Use a **solvated** protein system with the intended protonation, ions, and any cofactors to retain. Decide whether the crystallographic ligand is being replaced by ghosts. If so, prepare the model without that ligand (or prepare a consistent ligand-removed topology and coordinates), then equilibrate the intended system. The example deletes nearby waters; it does not delete a bound ligand. Preserve all parameter and stream files, including special ligand/cofactor parameters. PDB, PSF and serialized State must match in atom count **and order**; equal counts alone do not establish identity.

Required inputs are the CHARMM PSF, matching PDB, a CHARMM-GUI toppar.str with all referenced parameter files available to the FT reader, and preferably the equilibrated **OpenMM XML State**. File extensions such as .rst do not identify a format: a binary checkpoint, AMBER restart or CHARMM restart cannot be deserialized this way. With rst_name set, the driver takes positions and lengths from the State, then performs FT minimization and its own stage schedule; it is not resuming the original velocities. With an empty rst_name it uses the PDB coordinates and configured box_lengths (nm). Use an equilibrated PDB if relying on this fallback.

Equilibrating first with pressure coupling is fine. During FT+GBSA the supported cell is fixed, axis-aligned and orthorhombic. Check the **original** State vectors before running: this driver reduces vectors to lengths in restart handling and should not be used to flatten a tilted box. A cubic box is supported. Use [forces] barostat_type = none and fix all lambda bounds to 1 in ON and OFF.

## 3 · Make a separate driver/config pair

From the extracted repository root, after the quickstart installation:

```bash
cd "$FTROOT"
mkdir -p examples/new_pocket
cp examples/pocket/pocket.py examples/new_pocket/pocket.py
python -m py_compile examples/new_pocket/pocket.py
```

The supplied pocket driver is a documented adaptation in 0.6.0, not a new upstream driver or a validated example for your target. It requires a nonempty protein-site selection; checks that it survives water deletion; keeps the site restraint and the ghost-only continuity force; and removes the single-SG checks, messages and SG–ghost 0 link. It does not change GBSA, the ML model or the integrator. For a multi-atom centroid, inspect the imaged structure: selected atoms on opposite periodic images can put an arithmetic mean outside the pocket.

Set your own paths, filenames and selection below. The example selection is **illustrative**, not a claim that residues 101 and 102 define a pocket. Confirm the mapped chain and residue identities, especially if CHARMM-GUI renumbered them. Use absolute paths visible on the GPU node.

```bash
export INPUT_DIR=/absolute/path/to/new_system/openmm
export POCKET='protein and chainid 0 and (resSeq 101 or resSeq 102) and name CA'
export STATE_FILE=step4_equilibration.rst
export PSF_FILE=step3_input.psf PDB_FILE=step3_input.pdb TOPPAR_FILE=toppar.str
python - <<'PY'
import os, numpy as np, mdtraj as md, openmm as mm
from pathlib import Path
from openmm import app, unit
p=Path(os.environ["INPUT_DIR"])
pdb=md.load_pdb(str(p/os.environ["PDB_FILE"]))
psf=app.CharmmPsfFile(str(p/os.environ["PSF_FILE"]))
state=mm.XmlSerializer.deserialize((p/os.environ["STATE_FILE"]).read_text())
assert (p/os.environ["TOPPAR_FILE"]).is_file()
assert len(state.getPositions()) == pdb.n_atoms == psf.topology.getNumAtoms()
v=np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
assert np.allclose(v,np.diag(np.diag(v))) and (np.diag(v)>0).all(),v
idx=pdb.top.select(os.environ["POCKET"])
assert len(idx)>0
print("Box (nm):", np.diag(v))
print("Pocket atoms:", [str(pdb.top.atom(int(i))) for i in idx])
PY
```

Inspect those atoms in the actual structure; cross-check PSF/PDB atom and residue identities and the equilibrium-state provenance. Set the intended cavity volume (nm³) below, not a value chosen just because it worked in 4ONM. The driver removes int(volume / 0.0299) nearest waters before inserting ghosts. Over-removal creates a cavity; under-removal may leave initial overlaps. Inspect minimized_pos.pdb. The same choice belongs in both arms.

```bash
export CAVITY_NM3=0.40  # example only; choose for this pocket
export LEVI_MODEL=/home/alexrd/levi/assets/compress/compress_norm_111k.pt
python - <<'PY'
import configparser, os
from pathlib import Path
r=Path(os.environ["FTROOT"])
for arm in ("off","on"):
    c=configparser.ConfigParser()
    with (r/f"examples/4onm/{arm}.cfg").open() as f: c.read_file(f)
    c["run"].update(driver="pocket.py", model_path=os.environ["LEVI_MODEL"],
                    tag=f"new_pocket_{arm}_pilot", replicas="1")
    c["paths"].update(inputs_path=os.environ["INPUT_DIR"],output_base_folder="./outputs")
    c["inputs"].update(psf_name=os.environ["PSF_FILE"], pdb_name=os.environ["PDB_FILE"],
                       rst_name=os.environ["STATE_FILE"], toppar_str_name=os.environ["TOPPAR_FILE"])
    c["binding_site"].update(selection_string=os.environ["POCKET"],ligand_volume_nm3=os.environ["CAVITY_NM3"])
    # Shorten only the final production stage for the first pilot.
    steps=c["md"]["num_steps"].split(); steps[-1]="5000"; c["md"]["num_steps"]=" ".join(steps)
    with (r/f"examples/new_pocket/{arm}.cfg").open("x") as f: c.write(f)
PY
ft-solv plan examples/new_pocket/off.cfg
ft-solv plan examples/new_pocket/on.cfg --validate
ft-solv submit examples/new_pocket/on.cfg --validate
```

The example keeps the stock 25 ghosts and 25-ghost LEVI checkpoint, single replica, fixed-carbon reference and shared stage schedule. For 5 or 10 ghosts, start instead from the matched multi_nXX configs and corresponding multi checkpoint, and review initial spacing, charge constraints and available pocket volume. Adjust paths, Slurm resources and model validity for the target. If weights are not 1, recorded attribute derivatives are plugin-weighted. If you embed hooks in a different driver, the launcher expects it to accept the five arguments in the same order and use the configured output root.

## 4 · Gate a pilot on the actual numerical result

```bash
cd "$FTROOT"
python - <<'PY'
import json
from pathlib import Path
f=Path("examples/new_pocket/outputs/new_pocket_on_pilot_validation/run0/gbsa_validation_stage0/PASS.json")
r=json.loads(f.read_text()); assert r["passed"] and r["frames"]==10
PY
# Only after the above succeeds:
ft-solv submit examples/new_pocket/off.cfg
ft-solv submit examples/new_pocket/on.cfg
```

Inspect temperatures, energies, H5 charge bounds, matching trajectory and attribute counts, pocket occupancy and initial geometry in both pilots. Review force groups and the ON metadata; ensure the correction survives every LEVI rebuild and is absent from OFF. For the 5,000-step final pilot expect five frames with the stock reporting interval. Once satisfied, set a fresh tag per arm, restore the intended duration (e.g., 200,000 final steps) and increase replicas. Keep the control identical except for the treatment and tag. Alpha = 1 and fixed-carbon radii are a tested 4ONM starting point, not a calibration for the new pocket. Compare independent replica summaries before changing alpha or screening.

## Optional staging helper

For the stock 4ONM file layout, run `python examples/4onm/prepare_inputs.py /path/to/charmm-gui /fresh/path/inputs`. Inspect toppar.str and every referenced stream before launching. check_anchor.py checks the PDB for the example site. Equal atom counts are necessary but insufficient: compare PSF and PDB atom/residue identities in order and use the State produced with that exact topology. The generic pocket example has not been biologically validated on your new system.
