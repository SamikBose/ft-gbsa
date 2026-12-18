# FT-GBSA 0.6.0

Flexible Topology evolves a candidate inside a binding pocket by moving ghosts and changing their attributes. This extension adds an independent aqueous reference solvation alongside LEVI/COMPRESS: **Vcorr = −α (Gpolar + G_ACE)**. At a given α, more favorable estimated hydration raises the candidate’s design energy relative to a less favorably hydrated candidate. Vcorr itself can have either sign. It is not an experimental binding free energy, a water-contact counter, or a pocket restraint. This is a work in progress and the physics/methodology will be updated.

**Before production on a new installation:** Run the compiled-plugin "smoke test" on your GPU, then the ten-step numerical check on the intended protein and configuration. The CPU suite cannot certify your cluster's plugin or GPU. Keep the generated metadata, PASS.json and comparison.csv. For what was tested in this distribution, see [release verification](docs/release_checks.md).

**Supported:** Orthorhombic box, NVT, ghost λ=1. The current fixed-carbon mode gives zero direct GBSA sigma derivative; both modes give zero direct LJ epsilon derivative (i.e., GBSA can not change the sigma and epsilon's under current construction). The rest of FT still acts on those attributes. There is no general crossover value of total absolute charge or guaranteed reduction in each ghost’s charge. Alpha and radius choices require system-specific evaluation(!).

## Quick start

From a fresh extraction, inside your established FT environment with compatible OpenMM, mlforce_ft, continuity force, LibTorch and CHARMM-GUI inputs:

```bash

# The following environment is expected to have packages like flexible topology, mlforce_ft and openmmcontforce
conda activate <you_env_name_for_flextop_simulations>

# In the base folder
python -m pip install --no-deps -e .

## Please refer to the below libtorch model path if you are using this on Alex Dickson's cluster (Markov).
## Otherwise need to build your own libtorch (check mlforce_ft repo in ADicksonlab).

ft-solv build /home/alexrd/libtorch2.4 --out build-libtorch ## markov only


python examples/minimal.py

# Run this before invoking the GPU smoke test or simulation driver directly.
# Linux needs to find compiled libraries in two places:
#   1. Your active Conda environment: $CONDA_PREFIX/lib and its plugins directory.
#   2. Alex's shared Markov installation: the MLForce extensions and LibTorch 2.4.
# Leave the /home/alexrd paths unchanged if you use the lab's shared installation.
# On another server, replace them with the corresponding local directories.
# The final expression preserves any library paths already set in your shell.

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
