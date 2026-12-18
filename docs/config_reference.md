## Configure the simulation

Merge [examples/carbon.cfg](../examples/carbon.cfg) into the driver's ConfigParser input. Keep the driver's existing signal_force_weights and ghost count. Use a separate output directory per replica and condition.

| Setting | Example and interpretation |
|---|---|
| enabled, force_group | yes, 31 (unused group). Missing section or enabled=no gives the uncorrected control. |
| alpha | 1.0 illustrates the scale. Calibrate against replicated controls. Zero leaves the machinery attached but gives zero energy. |
| radius_mode, fixed_radius_nm, screening_scale | fixed, 0.170 nm, 0.72: carbon-like baseline for every ghost. These are hypotheses for continuous attributes. |
| radius_sigma_scale, radius_offset_nm | Only in sigma mode: intrinsic radius = scale × sigma + offset. The legacy 0.561231 × sigma is half the LJ minimum distance, not a fitted GB radius. |
| full_engulfment | yes includes the complete buried shell for unequal radii. Inactive for uniform radii and screening ≤1. |
| obc_offset_nm, distance_softening_nm | 0.009 conventional radius subtraction; 0.000001 numerical distance regularization. All allowed radii must exceed the offset. |
| solute_dielectric, solvent_dielectric, kappa_nm_inv | 1, 78.5, 0 for the example reference. Choose a consistent solvent convention. |
| probe_radius_nm, surface_coefficient_kj_mol_nm2 | 0.14 and 2.25936 for the ACE convention. Set coefficient to zero for a polar-only comparison. |
| backend, libtorch_executable | libtorch or python. For native export use an absolute executable path or the environment variable above. |

**Specify the carbon options explicitly.** For reproducibility the underlying defaults retain sigma mapping, screening 0.8 and full_engulfment=False. A fixed carbon-like radius does not reproduce atom-typed Amber radii. Prioritize α, radius assignment and screening for calibration.
