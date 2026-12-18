## 1 · What you are launching

Use the **same updated driver** for both conditions. Both run the same explicit-water protein simulation, ghost attributes, LEVI checkpoint, integrator, confinement and stage schedule. **ON** adds the isolated ghost assembly's aqueous-reference energy with a minus sign. **OFF** omits that force. OFF is the reference for asking what GBSA adds; it does not switch off COMPRESS/LEVI. Disabling the force is preferable to enabling it with alpha zero when testing an unmodified baseline: the latter still constructs the model and registry.

The stock pair in this release is **4ONM, 25 ghosts, alpha 1 when enabled**. It is not the 5/10-ghost set by default. The release also includes the separate, original six multi-checkpoint configs under `examples/4onm/multi_*.cfg`. Use matched ON/OFF files with the **same ghost count**. Five replicas means five independent jobs per condition; their trajectories are not expected to match step by step.

## 2 · Install once in the working simulation environment

On Markov use the existing environment in which ordinary FlexTop CUDA dynamics already runs. Required externally: FlexTop, OpenMM and its CUDA platform, the matching compiled mlforce_ft and continuity plugins and Python bindings, MDTraj, h5py, and their existing dependencies; for native export, a C++ compiler, CMake and the matching LibTorch installation. The package's mandatory pip dependency is only NumPy. Installing it alone does not install the simulation environment. A compatible Python torch is needed only for the Python exporter, not the Markov LibTorch route.

Extract the source ZIP in a **fresh** directory; do not overlay an older editable installation. If using the existing v0.6.0 checkout, start there instead. No Codex session or special submission shell script is needed.

```bash
# After copying ft-gbsa-0.6.0.zip to Markov:
mkdir -p "$HOME/ft_gbsa_handoff"
unzip ft-gbsa-0.6.0.zip -d "$HOME/ft_gbsa_handoff"
cd "$HOME/ft_gbsa_handoff/ft-gbsa-0.6.0"
conda activate mlf_ft_cov
export FTROOT="$PWD"
python -m pip install --no-deps -e .
command -v ft-solv
# Check from outside the checkout so the current directory does not mask an old install.
(cd /tmp && python -c 'from importlib.metadata import version; import ft_gbsa.integration as g; print(version("ft-gbsa-reference"), g.__file__); print(g.MODEL_OPTIONS)')
ft-solv build /home/alexrd/libtorch2.4 --out "$FTROOT/build-libtorch"
"$FTROOT/build-libtorch/ft_gbsa_libtorch" info
```

Expect **0.6.0**, an integration.py inside the intended checkout, and options including radius_mode, fixed_radius_nm and full_engulfment. A duplicate editable 0.2.0 install on Markov previously caused “Unknown [gbsa_reference] options”. Inspect `python -m pip show ft-gbsa-reference` from outside the checkout and rectify the stale installation before proceeding. The helper's info command reports the exporter environment, not a successful OpenMM GPU test.

## 3 · Test the actual plugin on a GPU

Use a compute node with a GPU allocation. The direct smoke-test command does not set the runtime library search path for you. The launcher does set it for its children if [run] paths are correct.

```bash
cd "$FTROOT"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/plugins:/home/alexrd/locallib/lib64:/home/alexrd/libtorch2.4/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python smoke_test_hpc_plugin.py --platform CUDA --precision single --backend libtorch \
  --libtorch-executable "$FTROOT/build-libtorch/ft_gbsa_libtorch" --carbon
```

Expect the JSON result to say `"passed": true`. This small test checks forces and attribute response through the plugin, before a protein structure is involved. If OpenMM says the platform lacks a required kernel, check plugin load failures using `python -c 'import openmm as m; import mlforce; print(m.Platform.getPluginLoadFailures())'`. A working torch executable alone is insufficient. Do not fix this by upgrading NumPy or installing an unrelated CUDA torch wheel.

## 4 · Prepare two comparable configs

Copy the pair **beside the originals**; relative paths are resolved from the cfg's directory. Edit the copies so that [paths] inputs_path points at the shared CHARMM-GUI openmm directory, [inputs] filenames exist, [run] model_path points at readable LEVI weights, and [slurm] partition, GPU, CPUs and walltime match your allocation. Keep the default relative driver and helper paths if the directory layout is unchanged. Give each condition a fresh tag. The outputs below assume the stock output_base_folder = ./outputs and tags carbon_on / carbon_off. Use new tags if those outputs exist.

```bash
cd "$FTROOT"
cp examples/4onm/on.cfg  examples/4onm/lab_on.cfg
cp examples/4onm/off.cfg examples/4onm/lab_off.cfg
diff -u examples/4onm/lab_off.cfg examples/4onm/lab_on.cfg
ft-solv plan examples/4onm/lab_on.cfg
ft-solv plan examples/4onm/lab_off.cfg
ft-solv plan examples/4onm/lab_on.cfg --validate
```

Read the resolved driver, model, output path, ON/OFF and replica list. A plan may print missing files without failing. Resolve **all** missing paths; paths must also be visible on the GPU node. Plan's “Validation: True” only means you requested validation mode. “False” on a production plan is normal. Neither is a numerical result.

## 5 · Validate the full ON system before production

```bash
ft-solv submit examples/4onm/lab_on.cfg --validate
# Record the Slurm job ID printed by submit. Supply your number to squeue / sacct.
# After the job finishes:
python - <<'PY'
import json
from pathlib import Path
folder = Path("examples/4onm/outputs/carbon_on_validation/run0/gbsa_validation_stage0")
result = json.loads((folder / "PASS.json").read_text())
assert result["passed"] and result["frames"] == 10, result
print("Full-system validation passed:", folder)
PY
```

If you changed the tag, stage or output folder, use the path from plan. This is a separate, short simulation: at the selected stage it advances ten single MD steps, captures states, and compares correction energies, Cartesian forces and attribute partials against NumPy and a separately evaluated scripted model. Inspect comparison.csv for actual errors. It exits instead of continuing production. A job ID, ten normal output frames, or a completed minimization is not a pass. Do not pass --validate for OFF: no correction exists to compare. For OFF, use a normal short pilot in a separately tagged config, with a shortened final schedule if needed.

## 6 · Launch production and check results

```bash
ft-solv submit examples/4onm/lab_off.cfg
ft-solv submit examples/4onm/lab_on.cfg
squeue -u "$USER"
# Alternative on an already allocated GPU, instead of submitting that replica:
# ft-solv run examples/4onm/lab_on.cfg --replica 0
```

There is no built-in dependency between submit commands: wait for the ON pass yourself. Do not run the same tag and replica twice. submit launches one Slurm job per replica; run executes selected replicas sequentially. The generated run directory contains input/resolved.cfg (the frozen settings, not copies of the model and all external inputs) and slurm-JOBID.out for a submitted job. The driver writes minimized_pos.pdb, heatingN.dcd (coordinates), trajN.h5 (attributes), heat_SDR_outN.csv (system energy/temperature). ON also writes gbsa_aqueous_reference.pt, gbsa_reference_metadata.json and gbsa_referenceN.csv (signed correction and parameter partials). Ordinary production does not write validation PASS.json.

```bash
# Stock six stages have indices 0 through 5. Check *all* replicas.
python - <<'PY'
from pathlib import Path
import h5py, mdtraj as md
root = Path("examples/4onm/outputs")
for tag in ("carbon_off", "carbon_on"):
    for rep in range(5):
        d = root / tag / f"run{rep}"
        with md.open(str(d/"heating5.dcd")) as tr, h5py.File(d/"traj5.h5") as h:
            n, q = len(tr), len(h["global_variables/0/charge"])
        assert n == q == 200, (d,n,q)
        assert (d/"gbsa_reference5.csv").exists() == (tag == "carbon_on"), d
        print(d,n,q)
PY
```

The stock final stage is 200,000 × 0.002 ps = 400 ps, saved every 1,000 steps. Examine each replica separately for stability and compare water-exposed charge at comparable total absolute charge, charge separation and pocket retention. This comparison evaluates a design choice. A numerical PASS alone does not show that alpha improves molecular realism or yields a binding free energy.

## Other ways to use the same launcher

```bash
# Use 5 ghosts with the multi-size LEVI checkpoint. Fix paths in both cfgs first.
ft-solv plan examples/4onm/multi_n05_a000.cfg
ft-solv plan examples/4onm/multi_n05_a070.cfg --validate
# For 10 ghosts choose multi_n10_a000.cfg and multi_n10_a070.cfg.
# Replace the entire solvation block from a separate file; check its tag/destination.
ft-solv plan examples/4onm/off.cfg --solv examples/4onm/solvation.cfg
```

The overlay may contain only [gbsa_reference]. It does **not** change the run tag: assign a distinct tag before running an overlay. A LEVI checkpoint must support your chosen ghost count. --replica uses zero-based indexing; --validate defaults to replica 0 and [run] validation_stage (normally 0). The complete CLI has four subcommands: build, plan, run, submit. There is no separate ft-solv status or analyze command in v0.6.0.

## Running with and without COMPRESS and GBSA

In the supplied 4ONM `anchor_after.py` driver with `mlforce_type = attrdiff`, we control COMPRESS and GBSA independently. We set `[run] force_scale = 0.0` to switch off COMPRESS and `[gbsa_reference] enabled = no` to switch off GBSA. Neither change disables the Cys87 anchor or the ordinary FT nonbonded interactions.

| Condition | `[run] force_scale` | `[gbsa_reference] enabled` | `[gbsa_reference] alpha` |
|---|---:|---|---|
| Neither COMPRESS nor GBSA | `0.0` | `no` | Ignored |
| COMPRESS only (NoGBSA) | `1.0` | `no` | Ignored |
| GBSA only (NoCompress) | `0.0` | `yes` | `0.7` |
| Both COMPRESS and GBSA | `1.0` | `yes` | `0.7` |

The driver multiplies `[run] force_scale` by `[forces] mlforce_scale` at each stage. Setting `force_scale = 1.0` preserves the existing COMPRESS schedule; setting it to `0.0` skips adding the COMPRESS force before minimization and at every stage rebuild. We leave both `mlforce_scale` and `nbforce_scale` unchanged. Here we use α = 0.7; for another comparison, we use the same α in both GBSA-on conditions.

### Example: five ghosts, COMPRESS off, GBSA on

From the repository root, we copy the existing five-ghost config. Keeping the copy in the same directory preserves its relative paths.

```bash
cp examples/4onm/multi_n05_a070.cfg \
   examples/4onm/multi_n05_nocompress_a070.cfg
```

In `multi_n05_nocompress_a070.cfg`, we change only these two entries in the **existing `[run]` section**:

```ini
tag = multi_n05_nocompress_a070
force_scale = 0.0
```

We leave `enabled = yes` and `alpha = 0.7` in `[gbsa_reference]`. We also keep the existing `model_path`: the v0.6.0 launcher checks that the checkpoint file exists even though the driver skips COMPRESS. The `mlforce_ft` plugin must remain installed because GBSA uses it to apply its own forces.

We preview the config and submit the ten-step GBSA validation:

```bash
CFG=examples/4onm/multi_n05_nocompress_a070.cfg
ft-solv plan "$CFG" --validate
ft-solv submit "$CFG" --validate
```

We check three things before submitting production:

1. **Plan:** We expect `GBSA ON` and the LEVI checkpoint listed with `(scale 0.0)`. Seeing the checkpoint path is normal. `Validation: True` means we selected validation mode; it is not a test result.
2. **Slurm log:** At the stage rebuild, `Skipping mlforce add (zero force scale)` confirms that the driver skipped COMPRESS.
3. **Validation result:** After the job finishes, we open `gbsa_validation_stage0/PASS.json` inside the validation replica directory printed by the launcher. A fresh file with `"passed": true` and `"frames": 10` confirms that the GBSA numerical checks passed on ten MD states. It does not establish long-run stability.

After validation passes, we submit production without `--validate`:

```bash
ft-solv submit "$CFG"
```

### Companion control: five ghosts, COMPRESS off, GBSA off

We copy the GBSA-only config so the ghost count, anchor, stage schedule, and other simulation settings stay the same:

```bash
cp examples/4onm/multi_n05_nocompress_a070.cfg \
   examples/4onm/multi_n05_nocompress_nogbsa.cfg
```

In the new copy, we change `[run] tag` to `multi_n05_nocompress_nogbsa` and `[gbsa_reference] enabled` to `no`. We keep `[run] force_scale = 0.0`. The stored `alpha` is ignored when GBSA is disabled.

```bash
CFG=examples/4onm/multi_n05_nocompress_nogbsa.cfg
ft-solv plan "$CFG"
ft-solv submit "$CFG"
```

For this control, the plan should show `GBSA OFF` and LEVI `(scale 0.0)`. We omit `--validate` because there is no GBSA force to test.

For analysis, **both vs. GBSA only** measures the effect of COMPRESS at fixed α. **GBSA only vs. neither** tests whether the solvation correction reduces charge separation without COMPRESS. **Both vs. COMPRESS only** tests the same solvation effect with COMPRESS active.


## v0.6.0 completion and release checks

STARTED marks an attempted run; it does not establish success. 
A normal production driver writes COMPLETE.json after the last stage returns and all observed step increments match the schedule. 
Validation writes a separate PASS.json, never a production completion marker. An interrupted job or an older directory must be inspected and preserved; retry under a fresh tag, not on top of its files. A v0.5.0 run without COMPLETE.json is not necessarily incomplete. For new runs confirm both the marker and final DCD/H5 counts. Read worst_errors in PASS.json for the largest absolute and scaled discrepancies and the associated frame and MD step. Stage 0 is a startup check. For a validation job at the start of the production stage set [run] validation_stage = 5 and use a fresh tag; it will first run all preceding stages. This is not a test of late production frames. For archived frames use the offline procedure.

## Postprocess the completed sweep

Use original synchronized per-stage DCD and H5 (the bundled driver reports them together), the minimized full-system PDB including ghosts, and the ON run’s metadata. The optional analysis dependencies are MDTraj and h5py. Use existing compatible versions on Markov; in a fresh analysis environment install the repository with `python -m pip install '.[analysis]'`. This command works without either torch or OpenMM.

```bash
D=/absolute/path/to/carbon_on/run0
python -m ft_gbsa.offline --top "$D/minimized_pos.pdb" --dcd "$D/heating5.dcd" \
  --h5 "$D/traj5.h5" --metadata "$D/gbsa_reference_metadata.json" \
  --on-csv "$D/gbsa_reference5.csv" --out split_on_run0
O=/absolute/path/to/carbon_off/run0
python -m ft_gbsa.offline --top "$O/minimized_pos.pdb" --dcd "$O/heating5.dcd" \
  --h5 "$O/traj5.h5" --metadata "$D/gbsa_reference_metadata.json" \
  --counterfactual --out split_off_run0
```

For OFF use only an ON reference with the same ghost count, global indices, box and intended GBSA settings. The alpha in that metadata is the hypothetical strength applied in postprocessing, never an applied OFF energy. Do not mix replicas, stages, decimated trajectories, or reporting strides. Equal counts are necessary, not sufficient evidence of synchronization; the ON comparison checks every reconstructed value against the corresponding recorded correction. DCD is lossy: the default absolute reconstruction threshold is 0.05 kJ/mol; it is independent of MD validation tolerances. Investigate alignment, units and rounding before changing it. The output directory must be new. Discard incomplete analysis results without COMPLETE.json.

components.csv contains raw Gpolar, GACE, signed Vcorr, mean and maximum effective/intrinsic radius ratio, net and total absolute charge, equal-mass Rg and centered charge moment. Positions, distances and Rg are nm; charges are e. Centered moment is a dipole magnitude for a neutral cluster. Rg and moment are blank when the periodic coordinates cannot be reconstructed consistently in one compact image. close_pairs.csv lists opposite-sign contacts with zero-based local ghost IDs, separation, individual charges and LJ widths. The default 0.20 nm cutoff is a diagnostic for the reported 1.9 Å pairs; change it with --cutoff-nm. A single close pair is not global collapse. Compare frequency/persistence per pair, charge magnitudes, Rg, nearest-neighbor distances and explicit-water contacts separately across replicas at matched N. B/a measures descreening by neighboring ghosts, not water exposure. Report each replica before aggregating across conditions.
