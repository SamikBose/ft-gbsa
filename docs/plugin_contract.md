# OpenMM and mlforce_ft: interface contract

Connect the differentiable isolated-ghost GBSA reference to OpenMM/FT.

Responsibilities and energy flow
-------------------------------
model.py contains the OBC2/ACE equations, parameter-to-symbol dictionary,
physical interpretation, calibration advice and literature citations. This
module reads setup options, exports that analytic model through TorchScript,
attaches its force and parameter registry to the existing System, and provides
CSV reporting. It does not introduce another solvation formula:

    Vcorr(x,q,sigma) = -alpha_corr * (G_polar + G_ACE)
    U_new = U_existing_FT + Vcorr.

Export backend (no change in equations)
--------------------------------------
Set [gbsa_reference] backend=libtorch to build the module with the native
ft_gbsa_libtorch executable, linked to the same external LibTorch as mlforce_ft.
Set libtorch_executable to its absolute path, or use the environment variable
FT_GBSA_LIBTORCH_EXECUTABLE. This route never imports Python torch. C++ compiles
the methods in native/gbsa_methods.ts and saves the usual .pt file at setup;
the MD plugin subsequently evaluates it in process. No subprocess supplies
forces during MD. The default backend=python retains Python model.py export.
FT_GBSA_BACKEND supplies the default when the config omits backend. Settings
and selected export backend are recorded in metadata. See README.md for
compilation, library-link checks and validation using an existing LibTorch.

The correction is an isolated aqueous-reference DESIGN term, not an exact
binding free energy or a second physical hydration potential for explicit
water. The parent FT driver should preserve explicit solvent, its LEVI force,
ghost interactions, attribute constraints, confinement and ContForce setup.
The driver adds this correction before the first Context and keeps it across
stage rebuilds. Python reporters only log results; the compiled mlforce_ft
plugin evaluates the model during MD and supplies the force contributions.

Where each input comes from
--------------------------
* [gbsa_reference] enabled: absence or enabled=no attaches no correction.
  This preserves the baseline force model, not bitwise stochastic trajectories.
* [gbsa_reference] MODEL_OPTIONS: alpha, solute_dielectric, solvent_dielectric,
  radius_sigma_scale, radius_offset_nm, obc_offset_nm, screening_scale,
  surface_coefficient_kj_mol_nm2, probe_radius_nm, distance_softening_nm and
  kappa_nm_inv, plus radius_mode, fixed_radius_nm and full_engulfment.
  These map directly to model.py's documented equations. Missing
  individual options use the values in MODEL_OPTIONS; unknown options raise.
  The adapter supplies gamma_SA=2.25936, rounding the model constructor's
  28.3919551/(4*pi). Written metadata captures the actual chosen values.
* [params] n_ghosts: the driver builds ghost_indices from this count. The
  adapter sets model n_ghosts=len(ghost_indices), not a second constant 25.
  The reviewed CUDA plugin requires an increasing contiguous terminal block.
* Box lengths: read from system.getDefaultPeriodicBoxVectors() after the
  driver has constructed the System. The original pilot drivers use restart box
  dimensions when provided, otherwise their configured initial dimensions.
  The adapter overrides the model's standalone (7.9,7.9,7.9) default. It reads
  the initial System box, not a live per-step Context box. Cubic cells are a
  supported special case of orthorhombic cells. Reporting checks for changes.
* initial_attr: driver-generated charge (e), LJ epsilon (kJ/mol), sigma (nm)
  and lambda (dimensionless). These set global-parameter initial values;
  current Context attributes, rather than these initial arrays, enter MD.
* [params] signal_force_weights: parsed as sf_weights by the parent driver
  and explicitly passed to add_gbsa_reference_force. If a direct caller omits
  that argument, the adapter reads the same required config option; there is
  no silent independent unit-weight default. A supplied argument takes
  precedence. Four finite nonnegative values are required, in plugin order
  [charge, epsilon, sigma, lambda]. The current ready configs contain all ones.
* sigma_min_nm: driver supplies the smallest scheduled lower bound, used to
  check c_sigma*sigma_min+c0>d0 in sigma mode; fixed mode checks its assigned
  radius instead. These are domain guards, not fitted constants.
* lambda_bounds and initial lambda: must all equal one. useLambda=False;
  no changing-lambda solvation coupling or derivative is implemented.
* barostat_type: must be 'none'; an already-present barostat is also rejected.
  Fixed orthorhombic NVT is an adapter/interface restriction, not a GB law.
* radius_mode=fixed sets every intrinsic radius to fixed_radius_nm. The
  carbon pilot sets 0.170 nm and screening_scale=0.72. Sigma remains a
  live attribute; this correction then contributes zero sigma derivative.
  full_engulfment=yes adds the complete shell in the ordered descreening
  integral. Legacy defaults are radius_mode=sigma, full_engulfment=no.
* [gbsa_reference] force_group: default 31, used to isolate correction energy
  and derivative queries. It must be unused and not reserved by later-stage
  LEVI/FT forces. Group numbers do not multiply any energy or derivative.
* output_dir/model_path, force names and report_interval: setup, file location,
  lifecycle and logging controls. They are not physical-model parameters.
* mlforce_module: optional dependency injection for tests; normal runs import
  mlforce. A mock object never validates the compiled plugin.

Driver settings outside the correction
--------------------------------------
force_scale times mlforce_scale[stage] scales LEVI, not Vcorr. The existing
nbforce_scale schedule, ghost nonbonded choices, charge/size bounds, net charge,
variance restriction and continuity/SG anchor settings remain their original
FT terms or constraints. Temperature, timestep, ghost mass and Cartesian/
attribute friction govern dynamics; they are not new GBSA coefficients and do
not automatically update the model's dielectric or salt reference. Configured
report_steps controls logging, not when the correction contributes forces.
Stable force names let the driver replace LEVI or remove a protein restraint
without accidentally removing GBSA after numeric force indices change.

Scalar derivatives versus configured signal weights
---------------------------------------------------
For an attribute theta in {charge, epsilon, sigma}, the model's true scalar
partial is dVcorr/dtheta. In the pinned plugin the derivative workspace receives

    D_theta = w_theta * dVcorr/dtheta,

where w_theta comes from signal_force_weights. The Cartesian contribution is
still -dVcorr/dx and the reported energy is still Vcorr. Thus alpha_corr scales
energy and all its scalar derivatives, while signal weights scale attribute
updates only. Nonunit weights are optimization controls, not a new common
potential for all coordinates/attributes. Changing these weights alone is not
a fluctuation-dissipation-consistent change of mobility and thermal noise.
The FT integrator consumes the contributions alongside other forces and then
applies its existing bounds/charge constraints. LJ epsilon has zero derivative
for this baseline model. Lambda is fixed and not used as a model input.

Weights are stored in gbsa_reference_metadata.json and captured validation
NPZs. Unit-weight reporter columns retain dV_d* labels; nonunit runs use
plugin_weighted_dV_d* labels. These reported values are positive energy
partials (weighted when configured), not negative attribute forces or the
post-constraint changes. validation.py checks the weighted plugin values
against weighted finite differences and checks the raw model separately.

Why a zero-energy parameter registry is present
----------------------------------------------
The reviewed PyTorchForceE2EImpl.getDefaultParameters() returns an empty map,
even though the public force API can store global-parameter entries. This is
verified in the pinned source below, not an assumption about every version.
The zero-energy CustomCVForce registers charge_gN, epsilon_gN, sigma_gN and
lambda_gN and requests their energy-parameter derivative slots. Its own energy
and derivatives are zero. The Torch plugin, not the registry, supplies the
actual correction derivatives. Other FT forces may register the same names;
their defaults must match. This explicit registration removes dependence on
which other forces happen to be present at a stage. It is interface plumbing,
not a solvation approximation or calibration parameter.

Plugin contract, units and execution device
------------------------------------------
The reviewed interface is forward_scale(x_A, signals, batch, tim), returning
one scalar in kJ/mol. Positions are angstrom and signals are [q_e,
epsilon_kJ/mol, sigma_nm]. The model multiplies x_A by 0.1 to obtain nm. The
plugin converts its coordinate gradients to OpenMM forces with a factor 10:
F_nm=-10*dV/dx_A. Attribute derivatives retain their native units and receive
the weights above. They are evaluated before any FT projection/clipping.

The adapter sets scale=1 and offset=0 because model.py already applies the
minus sign and alpha_corr. useAngstroms=True sets the coordinate convention;
useEdges=False supplies no graph; useTime=True supplies the required tim
argument, which this stationary model ignores. batch is also ignored by the
single-candidate model. useLambda=False matches the lambda=1 restriction.
Metadata reports settings; GBSAHandle is bookkeeping, not another Force.

In the audited mlforce_ft CUDA backend, OpenMM dynamics can run on CUDA while
the Torch model is explicitly evaluated on CPU. Model device compatibility
does not override that plugin choice. Building the native exporter does not
rebuild the plugin or move model execution onto the GPU. CPU model/adapter tests do
not establish compiled CUDA execution. Run the supplied cluster smoke test
and ten-frame validation for the installed plugin before interpreting a run.
NPT, triclinic geometry and variable lambda require explicit interface/model
extensions rather than bypassing the current guards.

Source provenance
-----------------
OBC2/ACE equations and parameter origins: module introduction in model.py.
Reviewed FT code is ADicksonLab/flexibletopology at
9aaa5c7d7fb68b2c3c83c83dc3431d597706198b, particularly
src/flexibletopology/utils/integrators.py. The adapter uses its existing
Cartesian-force and global-parameter derivative infrastructure.

Reviewed mlforce_ft commit: 94b9fa0170376e6aa4811f7f757cf8109b940b9a.
Relevant source paths:
- openmmapi/include/internal/PyTorchForceImpl.h (E2E empty defaults);
- platforms/cuda/src/CudaPyTorchKernelsE2E.cpp (units, weights and CPU tensors);
- platforms/reference/src/ReferencePyTorchKernelsE2E.cpp (Reference backend).
https://github.com/ADicksonLab/mlforce_ft/tree/94b9fa0170376e6aa4811f7f757cf8109b940b9a
https://github.com/ADicksonLab/flexibletopology/tree/9aaa5c7d7fb68b2c3c83c83dc3431d597706198b

The radius mapping, negative-reference design construction, independent force
attachment, registry, guards and reporting are additions in this package.
The original ContForce physics is retained, not rederived here. See
README.md for full pinned links and validation limits.

Pinned source links for the audited ABI: [mlforce_ft E2E CUDA kernel](https://github.com/ADicksonLab/mlforce_ft/blob/94b9fa0170376e6aa4811f7f757cf8109b940b9a/platforms/cuda/src/CudaPyTorchKernelsE2E.cpp), [FlexTop integrator](https://github.com/ADicksonLab/flexibletopology/blob/9aaa5c7d7fb68b2c3c83c83dc3431d597706198b/src/flexibletopology/utils/integrators.py), [continuity force](https://github.com/ADicksonLab/openmmcontinuityforce/tree/afeffaa73d7d63fc0bf6793f6a1551c18dc61f45).
