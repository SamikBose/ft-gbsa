"""Check the GBSA numerical implementation on saved or live MD states.

This file introduces no additional solvation model or physical fit parameter.
The equations, parameter provenance and calibration limits are documented in
model.py; configuration and plugin routing are documented in integration.py.
The native LibTorch backend builds/evaluates the same scripted equations
without Python torch. New captures save the backend and builder path. A caller
may override these when moving captures to another machine. The independent
NumPy reference and acceptance thresholds are unchanged.
Here the independent scalar-loop NumPy equations in reference_numpy.py are
compared with the scripted model and with correction-group outputs captured
from the actual plugin. A passing comparison establishes numerical agreement
for the tested states, not accurate hydration, improved FT designs, canonical
attribute sampling, production stability, or untested CUDA execution.

Quantities compared
-------------------
* Energy: Vcorr=-alpha*(G_polar+G_ACE), in kJ/mol, unweighted by signal weights.
* Cartesian forces: -dVcorr/dx_nm, in kJ/mol/nm. TorchScript inputs are angstrom,
  so its raw coordinate gradient is multiplied by -10 for this comparison.
* Raw TorchScript q and sigma derivatives: compared with central finite
  differences of Vcorr; no charge projection or variance constraint is applied
  when computing these partial derivatives.
* Plugin attribute values: compared with w_q*dVcorr/dq and
  w_sigma*dVcorr/dsigma, using the saved signal_force_weights vector in
  [charge, epsilon, sigma, lambda] order. These are not unweighted energy
  derivatives unless the weights are one. Zero weights are supported without
  division by a weight. The LJ-epsilon derivative must be zero. A variable-
  lambda derivative is not tested because the adapter fixes lambda=1.

Each new NPZ stores the actual positions, attributes, step/time, box, plugin
outputs, signal weights and settings_json. check_frame reconstructs the model
using those saved settings. Older captures lacking a weight vector are treated
as unit-weight captures because that package version hard-coded unit weights.
This compatibility rule is not a fallback for new simulation configuration.
The live capture verifies the Context box against the model's stored box;
standalone check_frame uses the serialized model settings.

Numerical checking choices, not physical parameters
--------------------------------------------------
check_frame uses relative tolerance 2e-4, absolute energy tolerance 0.02 kJ/mol,
and absolute force/attribute tolerance 0.05 in each quantity's stated units.
For plugin q/sigma outputs the absolute tolerance is multiplied by max(1,w).
The epsilon-zero comparison uses absolute tolerance 1e-7. These are engineering
acceptance thresholds for the float32 plugin interface versus float64 reference
calculations, not constants from the OBC/ACE papers. Finite-difference defaults
are position step 1e-5 nm, charge step 1e-5 e and sigma step 1e-6 nm, set in
reference_numpy.finite_differences. Near piecewise boundaries or a radius-domain
limit, investigate step-size convergence rather than merely loosening tolerances.

Live validation workflow
------------------------
FT_GBSA_VALIDATE=1 enables capture at FT_GBSA_VALIDATE_STAGE (default 0). At
that stage, advance ten individual MD steps using the attached compiled force,
save each state, recompute/check it and write comparison.csv. The state query
requests forces because the audited plugin fills derivative storage during
force evaluation. PASS.json is written only after all ten comparisons succeed.
The function then exits successfully before the normal production stage run.
A fresh stage directory is required; existing captures are not overwritten.
This diagnostic never substitutes a report-time Python callback for MD forces.
"""
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from openmm import unit

from .reference_numpy import components, finite_differences, DEFAULT_SETTINGS
from .backend import export_model, evaluate_model, resolve_backend


def check_frame(path, backend=None, libtorch_executable=None, *, error_details=None):
    """Check scalar gradients and the separately weighted plugin derivatives.

    Parameters
    ----------
    path : str or pathlib.Path
        NPZ captured by run_validation_if_requested, or an equivalent synthetic
        test fixture. Contains positions_nm, charge_e, sigma_nm, epsilon_kj_mol,
        plugin energy/forces/attribute outputs, step, time_ps and settings_json.
        New captures also contain signal_force_weights in plugin order.
    backend : {'python', 'libtorch'} or None
        Optional override; otherwise use the saved backend or legacy default.
    libtorch_executable : str or None
        Optional native evaluator override. Environment override takes priority
        over the path saved in the capture, allowing checks on another machine.

    Returns
    -------
    dict
        Frame identifiers, energies, maximum numerical discrepancies, weights
        and passed=True. Plugin q/sigma discrepancies are against weighted
        expected values; TorchScript gradients are checked unweighted.

    Raises
    ------
    AssertionError
        Any checked output is nonfinite or differs beyond the stated tolerances.
    ValueError
        Stored weights or model settings violate their domain requirements.
        Missing/malformed archive entries and read errors propagate normally.

    Notes
    -----
    Energy and Cartesian-force comparisons remain unweighted. Compare plugin
    attribute values with w_a*dV/da, but TorchScript autograd with unweighted
    finite differences. Older frames without weights used unit weights. The
    module introduction documents units, numerical thresholds and scope; this
    function does not establish experimental hydration accuracy or inspect
    whether the saved outputs came from a real plugin versus a test fixture.
    """
    with np.load(path, allow_pickle=False) as data:
        d = {k: data[k] for k in data.files}
    saved_backend = str(d['backend'].item()) if 'backend' in d else None
    backend = resolve_backend(backend or saved_backend)
    executable = libtorch_executable or os.environ.get('FT_GBSA_LIBTORCH_EXECUTABLE')
    if not executable and 'libtorch_executable' in d:
        executable = str(d['libtorch_executable'].item()) or None
    # Older package frames had hard-coded unit weights and no stored vector.
    weights = np.asarray(d.get('signal_force_weights', np.ones(4)), dtype=float)
    if weights.shape != (4,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('Saved signal_force_weights must be four finite nonnegative values')
    settings = json.loads(str(d['settings_json'].item()))
    x, q, sigma = d['positions_nm'], d['charge_e'], d['sigma_nm']
    ref = components(x, q, sigma, settings)
    fd = finite_differences(x, q, sigma, settings)
    complete = dict(DEFAULT_SETTINGS, **settings)
    options = {k: v for k, v in complete.items() if k != 'box_lengths_nm'}
    # Reproduce the float32 model interface independently of the MD plugin.
    with tempfile.TemporaryDirectory(prefix='gbsa_check_frame_') as tmp:
        model_path = Path(tmp)/'reference.pt'
        export_model(model_path, len(q), complete['box_lengths_nm'], options,
                     backend=backend, executable=executable)
        energy, force, deriv = evaluate_model(model_path, x,
            np.column_stack((q, d['epsilon_kj_mol'], sigma)),
            backend=backend, executable=executable)
    expected_plugin_dq = weights[0] * fd['dV_dq_kj_mol_e']
    expected_plugin_ds = weights[2] * fd['dV_dsigma_kj_mol_nm']
    rtol, energy_atol, gradient_atol = 2e-4, 0.02, 0.05
    comparisons = [
        ('plugin energy', d['plugin_correction_kj_mol'], ref['correction_kj_mol'], energy_atol),
        ('TorchScript energy', energy, ref['correction_kj_mol'], energy_atol),
        ('plugin forces', d['plugin_forces_kj_mol_nm'], fd['forces_kj_mol_nm'], gradient_atol),
        ('TorchScript forces', force, fd['forces_kj_mol_nm'], gradient_atol),
        ('plugin charge derivatives', d['plugin_dV_dq'], expected_plugin_dq, gradient_atol * max(1.0, weights[0])),
        ('plugin sigma derivatives', d['plugin_dV_dsigma'], expected_plugin_ds, gradient_atol * max(1.0, weights[2])),
        ('TorchScript charge derivatives', deriv[:, 0], fd['dV_dq_kj_mol_e'], gradient_atol),
        ('TorchScript sigma derivatives', deriv[:, 2], fd['dV_dsigma_kj_mol_nm'], gradient_atol),
        ('plugin epsilon derivatives', d['plugin_dV_depsilon'], np.zeros(len(q)), 1e-7),
        ('TorchScript epsilon derivatives', deriv[:, 1], np.zeros(len(q)), 1e-7),
    ]
    if complete["radius_mode"] == "fixed":
        comparisons.extend([
            ("fixed-radius plugin sigma partial", d["plugin_dV_dsigma"], np.zeros(len(q)), 1.e-7),
            ("fixed-radius TorchScript sigma partial", deriv[:,2], np.zeros(len(q)), 1.e-7),
        ])
    for name, actual, expected, atol in comparisons:
        if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
            raise AssertionError(f'{path}: nonfinite {name}')
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol,
                                   err_msg=f'{path}: {name}')
    if error_details is not None:
        for name, actual, expected, _ in comparisons:
            ref_array = np.asarray(expected, dtype=float)
            err = abs(np.asarray(actual) - ref_array)
            error_details[name] = {
                "absolute": float(np.max(err)),
                "scaled": float(np.max(err / np.maximum(1.0, abs(ref_array)))),
            }
    return {
        'step': int(d['step']), 'time_ps': float(d['time_ps']),
        'Gpolar_numpy_kj_mol': ref['polar_kj_mol'],
        'Gsa_numpy_kj_mol': ref['sa_kj_mol'],
        'Ghydration_numpy_kj_mol': ref['hydration_kj_mol'],
        'Vcorr_numpy_kj_mol': ref['correction_kj_mol'],
        'Vcorr_torchscript_kj_mol': float(energy),
        'model_backend': backend,
        'Vcorr_plugin_kj_mol': float(d['plugin_correction_kj_mol']),
        'abs_energy_error_kj_mol': abs(float(d['plugin_correction_kj_mol'])-ref['correction_kj_mol']),
        'max_force_error_kj_mol_nm': float(np.max(np.abs(d['plugin_forces_kj_mol_nm']-fd['forces_kj_mol_nm']))),
        'max_dq_error_kj_mol_e': float(np.max(np.abs(d['plugin_dV_dq']-expected_plugin_dq))),
        'max_dsigma_error_kj_mol_nm': float(np.max(np.abs(d['plugin_dV_dsigma']-expected_plugin_ds))),
        'weight_charge': float(weights[0]), 'weight_epsilon': float(weights[1]),
        'weight_sigma': float(weights[2]), 'weight_lambda': float(weights[3]),
        'passed': True,
    }


def write_results(rows, destination):
    """Write the accumulated comparison rows as a complete CSV snapshot.

    Parameters
    ----------
    rows : nonempty sequence of dict
        Results from check_frame with matching keys; the first row sets columns.
    destination : str or pathlib.Path
        CSV path, overwritten with the header and all supplied rows. Rewriting
        after each checked frame preserves the completed comparisons on failure.

    Returns
    -------
    None
    """
    with open(destination, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_validation_if_requested(simulation, handle, output_dir, stage):
    """Optionally capture and check ten MD steps at the selected stage.

    Parameters
    ----------
    simulation : openmm.app.Simulation
        Live simulation with the correction already attached. Each captured
        state follows one actual integration step; no Python force is injected.
    handle : GBSAHandle or None
        Adapter result identifying the correction group, count, box and weights.
        Enabled validation requires a non-None handle; alpha=0 is allowed.
    output_dir : str or pathlib.Path
        Run directory containing gbsa_reference_metadata.json. A fresh
        gbsa_validation_stage{stage} subdirectory receives NPZs and comparisons.
    stage : int
        Driver temperature-stage index; capture occurs only if it matches
        FT_GBSA_VALIDATE_STAGE, whose default is zero.

    Returns
    -------
    None
        If FT_GBSA_VALIDATE is not '1' or this is not the selected stage.

    Raises
    ------
    SystemExit
        Exit code zero after all ten comparisons pass, before production runs.
    ValueError
        Validation was requested without an attached correction, or a setting
        is invalid. An existing capture directory raises FileExistsError.
    AssertionError
        The live box changed or any numerical comparison failed. Failed
        comparisons do not write PASS.json; completed captures remain on disk.

    Notes
    -----
    Records settings and plugin weights so offline checks use the same model.
    Requests forces along with derivatives because the audited plugin fills
    its derivative workspace during force evaluation. Passing this diagnostic
    tests the executed states/platform only; it does not establish long-run
    stability or physical calibration. See the module introduction for details.
    """
    if os.environ.get('FT_GBSA_VALIDATE', '0') != '1':
        return
    if handle is None:
        raise ValueError('Validation requires enabled=yes; use alpha=0 for a zero-term test.')
    target = int(os.environ.get('FT_GBSA_VALIDATE_STAGE', '0'))
    if stage != target:
        return
    metadata = json.loads((Path(output_dir)/'gbsa_reference_metadata.json').read_text())
    settings = dict(metadata['model_options'], box_lengths_nm=metadata['box_lengths_nm'])
    indices = metadata['ghost_indices']
    directory = Path(output_dir)/f'gbsa_validation_stage{stage}'
    directory.mkdir(exist_ok=False)
    (directory/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    rows = []
    worst = {}
    for frame in range(10):
        simulation.step(1)
        state = simulation.context.getState(getPositions=True, getEnergy=True,
            getForces=True, getParameterDerivatives=True, groups={handle.group})
        box = np.asarray([v.value_in_unit(unit.nanometer) for v in state.getPeriodicBoxVectors()])
        np.testing.assert_allclose(box, np.diag(handle.box_lengths_nm), atol=1e-9, rtol=0)
        derivatives = state.getEnergyParameterDerivatives()
        parameters = simulation.context.getParameters()
        def attr(name):
            """Read the current Context attribute for every ghost in model order."""
            return np.array([parameters[f'{name}_g{i}'] for i in range(handle.n_ghosts)])
        def grad(name):
            """Read correction-group plugin partials, including configured weights."""
            return np.array([derivatives[f'{name}_g{i}'] for i in range(handle.n_ghosts)])
        path = directory/f'frame_{frame+1:02d}.npz'
        np.savez_compressed(path,
            positions_nm=np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))[indices],
            charge_e=attr('charge'), sigma_nm=attr('sigma'), epsilon_kj_mol=attr('epsilon'),
            lambda_value=attr('lambda'), box_nm=box,
            plugin_forces_kj_mol_nm=np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole/unit.nanometer))[indices],
            plugin_correction_kj_mol=state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole),
            plugin_dV_dq=grad('charge'), plugin_dV_dsigma=grad('sigma'), plugin_dV_depsilon=grad('epsilon'),
            step=simulation.currentStep, time_ps=state.getTime().value_in_unit(unit.picosecond),
            signal_force_weights=np.asarray(handle.signal_force_weights),
            backend=metadata.get('backend', 'python'),
            libtorch_executable=metadata.get('libtorch_executable', ''),
            settings_json=json.dumps(settings))
        errors = {}
        row = check_frame(path, error_details=errors)
        for key, metrics in errors.items():
            peak = worst.setdefault(key, {})
            for metric, value in metrics.items():
                if metric not in peak or value > peak[metric]["value"]:
                    peak[metric] = dict(value=value, frame=frame+1, step=row["step"])
        rows.append(row)
        write_results(rows, directory/'comparison.csv')
        print(f"GBSA check {frame+1:02d}/10: Gpol={row['Gpolar_numpy_kj_mol']:.8f}, "
              f"Gsa={row['Gsa_numpy_kj_mol']:.8f}, "
              f"Vcorr(plugin)={row['Vcorr_plugin_kj_mol']:.8f}, "
              f"Vcorr(numpy)={row['Vcorr_numpy_kj_mol']:.8f} kJ/mol: PASS", flush=True)
    (directory/'PASS.json').write_text(json.dumps({'passed': True, 'frames': len(rows),
        'worst_errors': worst, 'scaled_definition': 'max elementwise abs(error)/max(1, abs(reference)) in native units',
        'units': {'energy':'kJ/mol','forces':'kJ/mol/nm','charge derivatives':'kJ/mol/e','sigma derivatives':'kJ/mol/nm','epsilon derivatives':'dimensionless'},
        'stage': stage, 'scope': '10 actual MD states; numerical implementation check, not long-run stability'}, indent=2)+'\n')
    print(f'Ten-frame validation complete: {directory}. Stopping before production.', flush=True)
    raise SystemExit(0)
