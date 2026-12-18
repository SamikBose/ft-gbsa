# FT-GBSA 0.6.0

Flexible Topology evolves a candidate inside a binding pocket by moving ghosts and changing their attributes. This extension adds an independent aqueous reference solvation alongside LEVI/COMPRESS: **Vcorr = −α (Gpolar + G_ACE)**. At a given α, more favorable estimated hydration raises the candidate’s design energy relative to a less favorably hydrated candidate. Vcorr itself can have either sign. It is not an experimental binding free energy, a water-contact counter, or a pocket restraint. This is a work in progress and the physics/methodology will be updated.

**Before production on a new installation:** Run the compiled-plugin "smoke test" on your GPU, then the ten-step numerical check on the intended protein and configuration. The CPU suite cannot certify your cluster's plugin or GPU. Keep the generated metadata, PASS.json and comparison.csv. For what was tested in this distribution, see [release verification](docs/release_checks.md).

**Supported:** Orthorhombic box, NVT, ghost λ=1. The current fixed-carbon mode gives zero direct GBSA sigma derivative; both modes give zero direct LJ epsilon derivative. The rest of FT still acts on those attributes. There is no general crossover value of total absolute charge or guaranteed reduction in each ghost’s charge. Alpha and radius choices require system-specific evaluation(!).

## Quick start

From a fresh extraction, inside your established FT environment with compatible OpenMM, mlforce_ft, continuity force, LibTorch and CHARMM-GUI inputs:

```bash
conda activate mlf_ft_cov  # Markov example; substitute your FT environment name
python -m pip install --no-deps -e .

## Please refer to the below libtorch model path if you are using this on Alex Dickson's cluster (Markov).
## Otherwise need to build your own libtorch (check mlforce_ft repo in ADicksonlab).

ft-solv build /home/alexrd/libtorch2.4 --out build-libtorch ## markov only

python examples/minimal.py

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/plugins:/home/alexrd/locallib/lib64:/home/alexrd/libtorch2.4/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python smoke_test_hpc_plugin.py --platform CUDA --precision single --backend libtorch --carbon \
  --libtorch-executable "$PWD/build-libtorch/ft_gbsa_libtorch"

# Review the paths to CHARMM-GUI inputs, LEVI, native helper and output tags first.
ft-solv plan examples/4onm/on.cfg --validate

ft-solv submit examples/4onm/on.cfg --validate

# After a fresh PASS.json with frames=10, submit the two separate production arms:
ft-solv submit examples/4onm/off.cfg
ft-solv submit examples/4onm/on.cfg
```

The default examples use 25 ghosts. Six multi-checkpoint configs cover 5/10 ghosts and alpha off, 0.7 or 1.0. Use fresh output tags; do not overwrite an interrupted run. 
All existing production/reporting CSV conventions are preserved. OFF keeps LEVI active. NoCompress is a separate control.

## `ft-solv` command reference

Run `ft-solv --help` to list the commands, or use `ft-solv submit --help` (likewise for `build`, `plan`, or `run`) for help with one command.

| Command | Arguments and options | What it does |
|---|---|---|
| `build` | `LIBTORCH_ROOT [--out DIR]` | Compiles the optional native exporter against an existing LibTorch installation. No simulation config or GPU job is needed. The default build directory is `./build-libtorch`, relative to your current directory. |
| `plan` | `CONFIG [--solv FILE] [--validate] [--replica N]` | Previews GBSA ON/OFF, driver and LEVI paths, validation mode, replica IDs and output directories. Writes nothing and submits nothing. Check for “Missing on this machine” even if the command exits successfully. |
| `run` | `CONFIG [--solv FILE] [--validate] [--replica N]` | Runs the driver in the current environment, sequentially for the selected replicas. For the CUDA example on Markov, use this **inside an existing GPU allocation**. |
| `submit` | `CONFIG [--solv FILE] [--validate] [--replica N]` | Submits one Slurm job per selected replica using the config’s `[slurm]` partition, GPU request, CPUs per GPU and walltime. A job ID confirms submission, not completion. |

**Options shared by `plan`, `run`, and `submit`:**

- **`CONFIG`** is the main FT config. Its `[run]` section selects the driver, LEVI checkpoint, tag, replica count and LEVI force scale. GBSA strength is `alpha` in `[gbsa_reference]`, independent of LEVI force scale. Relative driver, model, input and output paths resolve from the main config’s directory.
- **`--solv FILE`** replaces the **entire** `[gbsa_reference]` section with the one in a separate config. The overlay must contain only that section. A relative `libtorch_executable` in the overlay resolves from the overlay’s directory. The overlay does **not** change the run tag: give a new condition a distinct tag before launching.
- **`--validate`** selects the ten-step numerical check at `[run] validation_stage` (default stage 0). It requires GBSA enabled, defaults to replica 0, and appends `_validation` to the tag. With `plan` it only previews the check. With `run` or `submit`, the driver stops after validation; look for `gbsa_validation_stageN/PASS.json` before submitting production separately.
- **`--replica N`** selects one **zero-based** replica. With `replicas = 5`, valid IDs are 0–4. Omit it for all configured production replicas, or combine it with `--validate` to check a replica other than 0.

**Examples from the repository root** (choose the command for your task; local and Slurm launches are alternatives):

```bash
# Build the helper once on Markov using Alex's LibTorch installation.
ft-solv build /home/alexrd/libtorch2.4 --out build-libtorch

# Preview all five production replicas: 5 ghosts, GBSA alpha = 0.7.
ft-solv plan examples/4onm/multi_n05_a070.cfg

# Preview the effect of a separate GBSA block without writing or submitting.
ft-solv plan examples/4onm/off.cfg --solv examples/4onm/solvation.cfg

# Validate replica 2 on a GPU you already have allocated.
ft-solv run examples/4onm/multi_n05_a070.cfg --validate --replica 2

# Alternatively, submit validation to Slurm (replica 0 by default).
ft-solv submit examples/4onm/multi_n05_a070.cfg --validate

# After validation passes: submit all production replicas.
ft-solv submit examples/4onm/multi_n05_a070.cfg
```

Each launched replica gets `output_base_folder/tag/runN/input/resolved.cfg`. Both `run` and `submit` refuse to overwrite an existing replica directory. To submit just one **fresh** production replica, append e.g. `--replica 4`. For an interrupted attempt with an existing directory, preserve its outputs and choose a fresh tag.

## Guide to the source

- [Alex: B2AR and 4ONM driver/config changes](docs/driver_and_config_changes.md) and [Python code guide](docs/python_code_guide.md)
- [Installation, config-based runs and validation](docs/how_to_run_gbsa_on_and_off.md); [new CHARMM-GUI pocket](docs/new_setup_from_charmmgui.md)
- [Physics and parameter provenance](docs/physics.md); [plugin ABI, units and derivative weights](docs/plugin_contract.md)
- [Offline ON/OFF trajectory decomposition](docs/offline.md); [configuration reference](docs/config_reference.md); [porting hooks](docs/porting.md)
- [Same-system reference diff for reading](examples/4onm/driver.patch), [release changes](CHANGELOG.md)

```mermaid
flowchart TD
  D["FT driver"] --> S["OpenMM System"]
  S --> L["LEVI: staged scale, example group 30"]
  S --> G["GBSA model and zero-energy registry: example group 31"]
  L --> I["FT integrator"]
  G -->|"Position forces and weighted attribute partials"| I
```

TorchScript here serializes analytical equations, not learned weights. The full release includes editable Word copies in docs/word. Protein inputs and LEVI checkpoints are external.
