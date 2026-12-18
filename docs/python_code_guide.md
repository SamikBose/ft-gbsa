## Read these three files first

**model.py defines the energy. backend.py creates and reopens the saved module. integration.py decides which OpenMM particles it sees, installs it, and records its contribution.** They are distinct so the Markov driver can use LibTorch without importing Python torch. It is the compiled mlforce_ft OpenMM kernel, not backend.py or a per-step Python callback, that evaluates the installed module during MD. The Python package leaves the upstream FT integrator intact.

| When | Caller → callee | Result |
|---|---|---|
| Submission | ft-solv → launch.jobs | Frozen config and five-argument driver invocation for each replica |
| System construction | driver → integration → backend | Export analytical model for this ghost count and box; register derivatives and attach group-isolated correction once |
| MD force evaluation | OpenMM → mlforce_ft → scripted forward_scale | One energy; autodiff propagates to positions and live attributes. LEVI is an independent force |
| Each stage | driver restores state/parameters → reporter | Group-only correction CSV; disabled handle adds nothing |
| Validation job only | validation → reference_numpy and backend | Ten actual states compared to independent equations and finite differences; fail or write PASS.json |

## What the two forces compute

In the supplied configuration the effective potential is the ordinary FT potential (including explicit water, ghost/environment interactions and restraints), plus the stage-scaled LEVI term, **minus** alpha times the computed hydration energy of the **isolated ghost assembly in its current geometry**. The protein and actual water molecules do not enter the continuum calculation. This subtraction disfavors candidates made artificially attractive by ignoring their favorable aqueous reference. It is a design term, not the binding free energy of the simulated protein and not a second solvent model for the entire box. A favorable aqueous energy of −20 kJ/mol contributes **+20 kJ/mol at alpha = 1**.

$$V_{\mathrm{corr}}=-\alpha\,(G_{\mathrm{pol}}+G_{\mathrm{ACE}}).$$

For the default zero salt, charges $q_i$ are the instantaneous FT charges in elementary-charge units; $B_i$ is the effective Born radius. The sum includes self energies once ($f_{ii}=B_i$); the one-half corrects the ordered pair count.

$$G_{\mathrm{pol}}=-\frac{k_e}{2}\left(\frac{1}{\epsilon_{\mathrm{in}}}-\frac{1}{\epsilon_{\mathrm{out}}}\right)\sum_{ij}\frac{q_i q_j}{f_{ij}}.$$

$$f_{ij}=\sqrt{r_{ij}^2+B_i B_j\exp[-r_{ij}^2/(4B_iB_j)]}\quad(i\ne j).$$

Here $r_{ij}$ is the regularized minimum-image distance. With nonzero kappa the outside factor becomes $\exp(-\kappa f_{ij})/\epsilon_{\mathrm{out}}$. The intrinsic radius $a_i$ is an input (fixed carbon baseline, or affine in LJ sigma). The offset radius is $o_i=a_i-\delta$; neighbors exclude solvent using screened radii $S_j o_j$. With pair descreening integrals $I_{ij}$ and self descreening excluded:

$$\psi_i=o_i\sum_{j\ne i}I_{ij}.$$

$$B_i^{-1}=o_i^{-1}-a_i^{-1}\tanh(\psi_i-0.8\psi_i^2+4.85\psi_i^3).$$

Full engulfment adds the complete-shell contribution when a neighbor encloses the inner sphere. Even with fixed intrinsic radii, moving the ghosts changes the effective Born radii. ACE uses an effective exposed area, not a geometric surface sampled with explicit water:

$$G_{\mathrm{ACE}}=4\pi\gamma\sum_i(a_i+r_p)^2(a_i/B_i)^6.$$

## Model and plugin contract

- One candidate with N ghosts. Plugin positions: [N,3] in Å; signals: [N,3] in **charge (e), LJ epsilon (kJ/mol), LJ sigma (nm)** order. Batch and time are accepted for interface compatibility. The model converts lengths internally and returns one correction in kJ/mol. This epsilon is not a dielectric.
- Python path: script the module with torch.jit.script, save, then load the named **forward_scale** method. LibTorch path: define equivalent scripted methods from native/gbsa_methods.ts and serialize from C++. This is a differentiable analytical TorchScript object, not a trained neural network and not merely a trace of forward. A graph that exports only forward is insufficient for the inspected mlforce_ft interface.
- Cartesian force is minus the energy gradient: a gradient per Å requires a factor of 10 for force per nm. The plugin writes **positive** parameter partials, multiplied by the configured weights in q, epsilon, sigma, lambda order; the FT integrator applies its own update/constraints. Fixed-radius GBSA has zero direct sigma derivative; both modes have zero direct LJ epsilon derivative. Other FT forces may still change these attributes. Nonunit attribute weights do not rescale the Cartesian force or scalar energy.
- The model captures its periodic cell at export. Do not use a moving or tilted box, lambda dynamics, multiple batched candidates, or a nonterminal/noncontiguous ghost list with this adapter. According to the release's pinned CUDA source audit the inspected plugin executes Torch on CPU even on the OpenMM CUDA platform; a CUDA OpenMM job does not imply GPU tensors in this kernel.

## Which knobs affect the model?

| Option | Package fallback → shipped ON config | Meaning |
|---|---|---|
| enabled; alpha | off if absent; 1 → on, 1 | Construct force; strength of signed design correction, independent of LEVI |
| radius_mode; fixed_radius_nm | sigma; 0.17 → fixed; 0.170 nm | Carbon-sized test assigns one intrinsic radius to every ghost, not a carbon identity |
| radius_sigma_scale; radius_offset_nm | 0.5612310241546865; 0 nm | In sigma mode only: a = scale × sigma + offset; LJ half-minimum rule is not calibrated GB typing |
| obc_offset_nm; screening_scale | 0.009 nm; 0.8 → 0.009; 0.72 | Subtract from intrinsic radius; scale the neighbor's offset radius for descreening |
| full_engulfment | false → yes | Include complete-shell overlap branch |
| solute_dielectric; solvent_dielectric | 1.0; 78.5 | Relative permittivities of solute and aqueous reference |
| kappa_nm_inv | 0 | Inverse screening length; zero gives the unscreened dielectric factor |
| surface_coefficient_kj_mol_nm2; probe_radius_nm | 2.25936; 0.14 | ACE coefficient and solvent probe radius |
| distance_softening_nm | 0.000001 | Avoid r = 0 singularity in off-diagonal pair calculations, not a chemical radius |
| force_group | 31 | Unused OpenMM group for isolating the correction; reserved FT groups may not be reused |
| backend; libtorch_executable | explicit cfg on Markov: libtorch + helper path | Select setup/evaluation route. Otherwise backend resolves explicit → FT_GBSA_BACKEND → python |
| n_ghosts; box; signal_force_weights | from driver, System and [params] | Set dimensions, minimum-image distances and plugin attribute weights; not new GBSA keys |

Changing alpha, the ghost radius or screening changes the design model. Do not transfer a parameter fitted in one system as a measured universal constant. Keep the on/off model, LEVI stage schedule and force weights matched in paired comparisons.


## Source inventory (v0.6.0)

Function names below are the actual definitions in this release. See the local docstrings for call signatures, units and exceptions.

### examples/4onm/anchor_after.py

Runnable six-stage 4ONM driver. Reads five positional arguments, selects the site, makes a cavity, appends ghosts, installs continuity, anchor, LEVI and optional GBSA, minimizes, rebuilds each stage and restores state and parameters. Writes H5/DCD and correction outputs. Owns biological assumptions and GPU/platform settings; the GBSA package does not select Cys87.

### examples/4onm/anchor_before.py

Historical same-system control driver, not Alex’s original B2AR script. Builds the anchored system, runs staged LEVI dynamics and writes baseline trajectory/attribute outputs. It does not read the optional correction; the launcher rejects using it to claim GBSA ON. Prefer the after driver for both arms of a controlled comparison.

### examples/4onm/check_anchor.py

Verifies the expected unique 4ONM anchor identity in a PDB; it cannot validate PSF or State provenance.

### examples/4onm/prepare_inputs.py

Stages PSF, PDB, OpenMM State and parameter files from an equilibrated CHARMM-GUI job.

- `prepare`: Copy the PSF, PDB, OpenMM State and CHARMM streams without changing the inputs.

### examples/driver_hooks.py

Two small library-style examples for adapting a working FT driver. install runs before the first Context; begin_stage attaches the reporter and optionally invokes validation after state restoration. These functions do not create a protein, an integrator, an sbatch script or a complete simulation.

- `install`: Call once per System, before creating any Context (including minimization).

- `begin_stage`: After restoring the state, before stepping each stage (zero-based index).

### examples/minimal.py

Three-site worked example: prints the two energy components, signed correction, intrinsic/Born radii and charge/sigma partials.

### examples/pocket/pocket.py

Example driver for a noncovalent protein pocket. Keeps the ghost-only continuity force and site restraint, omits the 4ONM sulfur tether.

### ft_gbsa/__init__.py

Lazy package entry point. Accessing GhostGBSAReference imports the optional Torch model; merely importing the package does not. This is why Markov can use a Python launcher and C++ LibTorch without installing Python torch.

- `__getattr__`: Load the optional Python Torch model only when explicitly requested.

### ft_gbsa/backend.py

Backend selection and serialization boundary. export_model writes a TorchScript artifact either using Python Torch or the native executable; native export checks protocol and sends settings in the expected order. evaluate_model takes nm and a three-column signal matrix and returns energy, Cartesian forces and signal partials outside MD, e.g. for validation. A broken native backend is an error, not an invitation to silently switch models.

- `resolve_backend`: Return explicit selection, then FT_GBSA_BACKEND, then legacy 'python'.

- `resolve_executable`: Resolve an executable argument/env/PATH entry; do not infer library paths.

- `_run`: Run a native setup/diagnostic command without a shell; expose failures.

- `_validate`: Check the same constructor domains for both model-building routes.

- `export_model`: Atomically export the run-specific module and return backend provenance.

- `evaluate_model`: Return scalar, Cartesian forces and raw attribute partials for validation.

### ft_gbsa/completion.py

Claims a fresh run; atomically publishes completed stage counts. Refuses to overwrite partial or legacy outputs.

- `claim_run`: Return False for verified completion; otherwise claim a fresh output directory.

- `mark_complete`: Publish a marker only after all stage integrations have returned successfully.

### ft_gbsa/integration.py

OpenMM adapter. Checks the setting names, radius domain, barostat, box, lambda, ghost layout and group availability. Exports once per System. CustomCVForce("0") registers global parameter names and derivative slots; it adds no potential energy. The E2E force loads the separate module. Returns GBSAHandle, or None when OFF. Reporter queries only the assigned group including forces so the plugin fills derivative storage. Records model metadata and weights. remove_force_by_name targets a unique force during stage replacement.

- `GBSAHandle`: Immutable bookkeeping returned after the correction is attached.

- `remove_force_by_name`: Remove one named force from a System before rebuilding its Context.

- `_orthorhombic_box_nm`: Read and validate the fixed cell stored on the OpenMM System.

- `add_gbsa_reference_force`: Build, script, save and attach the isolated-ghost aqueous reference.

- `GBSAReferenceReporter`: Write correction-only energies and attribute derivatives to a CSV file.

- `GBSAReferenceReporter.__init__`: Configure logging without immediately opening the output file.

- `GBSAReferenceReporter.describeNextReport`: Tell OpenMM when to call this reporter and request energy state data.

- `GBSAReferenceReporter.report`: Evaluate the correction group and append one finite-valued CSV row.

- `append_gbsa_reporter`: Attach the CSV reporter to a Simulation if the correction is enabled.

### ft_gbsa/launch.py

Console front end with no Torch/OpenMM import at submission. Resolves config and optional overlay, stages the effective cfg in a unique per-replica input directory, prepares runtime paths, and invokes the driver locally or via sbatch. Plans do not evaluate a single MD step. build compiles the optional helper from the packaged native sources.

- `resolve`: Resolve user paths relative to their configuration file.

- `read_config`: Replace only the GBSA section when a separate correction file is supplied.

- `build`: Compile only the optional LibTorch exporter, using the installed sources.

- `jobs`: Prepare a frozen input for each replica and execute or submit it.

- `main`: CLI entry point; no OpenMM or Torch import on the submission node.

### ft_gbsa/model.py

Authoritative Python analytical model. Constructor fixes N, box and model constants. cavity_radii maps sigma or broadcasts a fixed radius. energy_components computes polar energy, ACE energy, Born and intrinsic radii using float64 intermediates. forward_scale translates the plugin ABI and returns the signed, scaled scalar; forward delegates. Use energy_components when you need separate terms; it takes nm rather than the Å accepted by forward_scale.

- `GhostGBSAReference`: OBC2 polar and ACE nonpolar reference with conservative scalar gradients.

- `GhostGBSAReference.__init__`: Initialize model parameters and fixed geometric buffers.

- `GhostGBSAReference.cavity_radii`: Assign intrinsic radii from sigma or use one fixed radius for every site.

- `GhostGBSAReference.energy_components`: Evaluate isolated-candidate polar and ACE energies with OBC2 radii.

- `GhostGBSAReference.forward_scale`: Return the negative aqueous-reference scalar for mlforce_ft.

- `GhostGBSAReference.forward`: Expose the same plugin-compatible scalar through nn.Module.forward.

### ft_gbsa/offline.py

Evaluates the NumPy reference on synchronized DCD/H5 records; checks recorded ON corrections, labels OFF results counterfactual, and reports geometry and close pairs in separate files. No MD or torch required.

- `evaluate`: Compute the reference and assembly diagnostics; lengths nm, charges e.

- `main`: Create a new analysis directory; COMPLETE.json identifies successful output.

### ft_gbsa/reference_numpy.py

Independent offline numerical reference. Explicit atom/pair loops reproduce the OBC2 and ACE components without PyTorch or OpenMM. finite_differences perturbs coordinates, charge and sigma to test gradients. Use for regression and sign/unit checks; it is intentionally not the production force or an Amber calculation.

- `_prepare`

- `components`: Evaluate direct OBC2/ACE equations and the negative reference correction.

- `finite_differences`: Central finite differences of Vcorr, recomputing Born radii each time.

### ft_gbsa/validation.py

Captures isolated correction-group data on ten successive MD steps. check_frame consumes a saved NPZ state; compares plugin output and re-exported scripted model to independent NumPy and finite differences; accounts for weights, and checks zero epsilon and (in fixed mode) zero sigma response. Writes per-frame NPZs, comparison.csv, and PASS.json only on success. Stops the validation job; does not grade sampling or calibrate alpha.

- `check_frame`: Check scalar gradients and the separately weighted plugin derivatives.

- `write_results`: Write the accumulated comparison rows as a complete CSV snapshot.

- `run_validation_if_requested`: Optionally capture and check ten MD steps at the selected stage.

### smoke_test_hpc_plugin.py

Command-line end-to-end test on a tiny OpenMM System. Isolates correction energy, Cartesian forces, parameter partials and an attribute update. --carbon requests the shipped fixed-radius test family. Run with the real plugin on a GPU node before full-system validation.

- `main`

### tests/test_integration.py

Exercises force registration, names, derivatives, rebuild and rejected settings/weights using a controlled plugin substitute. Does not certify the CUDA plugin.

- `setup`

- `test_registry_context_rebuild_and_plugin_arguments`

- `test_invalid_runtime_config_rejected`

- `test_disabled_and_name_removal`

- `test_driver_weights_and_runtime_dimensions`

- `test_invalid_signal_weights_rejected`

- `test_inherited_vs_explicit_unknown`

### tests/test_launch.py

Creates mock inputs and driver and intercepts submission to test CLI argument order, validation settings, job paths and isolated queued configs; no Slurm cluster required.

- `setup_inputs`

- `test_local_and_validation`

- `test_queued_jobs`

- `test_old_driver_rejected_for_gbsa`

### tests/test_libtorch_backend.py

Tests native export, energy/gradient reference checks, saved-frame corruption, adapter registration, radius-domain rejection and explicit backend errors.

- `no_python_torch`: Fail if any exercised native path tries to import Python torch.

- `sample`: Generate a deterministic candidate away from finite-difference switches.

- `native`: Export and evaluate a fresh module with complete run-specific settings.

- `test_native_equations_and_all_gradients`

- `test_native_saved_frame_checker_and_corruption`

- `test_native_adapter_registration_and_config`

- `test_native_domain_failure`

- `test_native_no_silent_fallback`

### tests/test_libtorch_parity.py

Checks Python-exported and native-exported energy/gradient agreement when both runtimes are available. Use after changing one implementation of the equations.

- `test_python_native_export_parity`: Compare saved-module outputs and all gradients at identical input precision.

### tests/test_model.py

Checks compatible parameter cases against OpenMM OBC2, finite differences, invariance, overlap behavior and saved TorchScript interface. Parameter agreement is necessary for this comparison.

- `sample`

- `scalar`

- `test_openmm_obc2_energy_and_coordinate_forces`

- `test_finite_difference_position_charge_sigma`

- `test_invariance_and_conservation`

- `test_finite_overlap_and_zero_alpha`

- `test_plugin_contract_torchscript_and_epsilon_derivative`

### tests/test_pilot_models.py

Exercises fixed-radius independence from sigma, response to live charge and geometry, and the complete-shell integral against independent radial quadrature. Includes both export paths where available.

- `TestPilotEquations`

- `TestPilotEquations.test_sigma_independence_with_live_charge_and_geometry`

- `TestPilotEquations.test_complete_shell_against_independent_radial_quadrature`

- `TestPilotEquations.check_exporter`

- `TestPilotEquations.test_python_exporter`

- `TestPilotEquations.test_libtorch_exporter`

### tests/test_reference_validation.py

Checks independent numerical equations and finite differences; damaged saved data must be rejected. Failures can reveal sign, unit or data-alignment errors.

- `configuration`

- `test_independent_loop_equations_and_all_gradients`

- `test_saved_frame_checks_detect_corruption`

### tests/test_release060.py

Checks completion, real Reference-platform CSV reporting and safeguards, CLI error handling, and offline ON/OFF trajectory reconstruction.

- `test_partial_and_complete`

- `test_legacy_dcd_not_skipped`

- `test_csv_contract`

- `test_offline_real_files`

- `test_runtime_error_exit`

### tests/test_saved_interface.py

Loads the serialized fixed-carbon model and checks its exported interface and behavior. Detects an artifact that exports successfully but cannot satisfy the expected call contract.

- `test_saved_carbon_interface`: Reload the actual example export, vary both inputs and differentiate it.

## Reading validation and production data

The validation CSV and per-stage production CSV retain their v0.5.0 schemas. PASS.json now includes extrema by observable and frame; COMPLETE.json belongs to production run accounting. A second model call has not been added to a monitoring callback. Use the independent offline command for the polar/ACE split and close-pair diagnostics; see offline.md. Matching energies is an implementation test, not evidence that alpha improves sampling.

## Interpreting the fixed-carbon model

ACE is independent of charge at fixed coordinates and intrinsic radii. Scaling one fixed charge pattern by t scales the polar energy by t², but redistributing those charges changes the result even at the same total absolute charge. There is no universal sign crossover. Lowering the total energy does not guarantee every individual charge becomes smaller. Use the offline diagnostics to distinguish lower charge magnitude, local pairing of opposite charges, and global compaction. This release introduces no repulsion term, no change to alpha and no change to the FT integrator.
