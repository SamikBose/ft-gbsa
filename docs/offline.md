# Reconstruct solvation and diagnose close pairs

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
