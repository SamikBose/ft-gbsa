# FT-GBSA 0.6.0 release verification

The v0.5.0 release ZIP was the source baseline. The complete v0.6.0 CPU suite passed: **67 passed, zero skipped**, with Python 3.12, PyTorch/LibTorch 2.4.0 CPU, OpenMM 8.6.1, an actual native helper compiled from this tree and the Reference OpenMM platform. MDTraj and h5py exercised trajectory I/O. No existing parity tolerances were relaxed.

- The executable statements in model.py match v0.5.0 (only its module introduction moved). The NumPy reference, backend, native model methods, C++ exporter and native CMake file match the v0.5.0 archive byte for byte. The fixed-carbon and sigma modes are both covered by serialized model tests.
- OpenMM OBC2/ACE energy and Cartesian forces agree in the independently specified fixed-carbon pilot (0.170 nm, screening 0.72) and the original sigma pilot. This tests the chosen GB parameters, not their transferability to a new system.
- The v0.5.0 production reporter and append helper are unchanged at source level. A real Reference Simulation with a stand-in correction force tested emitted headers, weighted versus unit-weight column labels, ordering, interval, derivative values, nonfinite and changed-box rejection, and OFF behavior. comparison.csv retains its original field names and order; extra diagnostics are in PASS.json.
- The independent ten-state validation/reporting path was exercised using a known-zero stand-in correction. Additional saved-frame, finite-difference and native-exporter tests exercised nonzero correction energies and gradients.
- Offline reconstruction was exercised with actual small DCD, PDB, H5 and CSV files, both arms, and a deliberately mismatched logged correction. This is a fixture test, not a reanalysis of Markov production.
- Archived/truncated directories, partial completion, observed step counts, launch failure status and matching completion records are covered. Neither validation nor a DCD alone marks a production run complete.
- Wheel and source distribution build successfully. The release ZIP is a source tree with the workflow, examples, tests and guides; it contains neither model weights nor platform-specific compiled binaries.

To reproduce in an isolated development environment, install the test extras including OpenMM and PyTorch compatible with your LibTorch, then:

```bash
ft-solv build /path/to/libtorch --out build-native
export FT_GBSA_LIBTORCH_EXECUTABLE="$PWD/build-native/ft_gbsa_libtorch"
OPENMM_CPU_THREADS=1 python -m pytest -q
python -m build
```

**Not tested here:** a live Markov Slurm queue, the actual cluster mlforce_ft/ContForce CUDA plugins, or a new biological-system MD trajectory. Repeat the GPU smoke test and full-system validation after switching the installed package; use fresh tags. The previous v0.5.0 Markov runs are not v0.6.0 GPU tests.
