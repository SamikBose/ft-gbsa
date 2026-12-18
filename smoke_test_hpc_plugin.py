#!/usr/bin/env python3
"""Run on the HPC environment that already provides mlforce_ft and FT.

This validates the actual compiled plugin on a small isolated ghost system,
then performs one deterministic step with the existing FT integrator. It does
not load LEVI or claim to validate a production protein simulation.
"""
import argparse
import configparser
import json
import tempfile
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

from ft_gbsa.integration import add_gbsa_reference_force
from ft_gbsa.backend import evaluate_model
from flexibletopology.utils.integrators import CustomHybridIntegratorRestrictedChargeVariance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", default="CUDA", choices=["CUDA", "Reference"])
    parser.add_argument("--backend", choices=["python", "libtorch"],
                        help="Default: FT_GBSA_BACKEND, otherwise python")
    parser.add_argument("--libtorch-executable", help="Native builder/evaluator path")
    parser.add_argument("--precision", default="single", choices=["single"],
                        help="Use the single precision mode configured by the example FT drivers")
    parser.add_argument("--carbon", action="store_true", help="Test the fixed-carbon pilot, including its zero sigma derivative")
    args = parser.parse_args()
    system = mm.System()
    for _ in range(5):
        system.addParticle(20.0)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(7.9, 0, 0), mm.Vec3(0, 7.9, 0), mm.Vec3(0, 0, 7.9))
    ghost_indices = [2, 3, 4]
    attrs = {"charge": np.array([0.2, -0.35, 0.15]),
             "epsilon": np.array([0.5, 0.6, 0.4]),
             "sigma": np.array([0.28, 0.32, 0.30]), "lambda": np.ones(3)}
    xyz_nm = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2],
                       [1.0, 1.0, 1.0], [1.25, 1.0, 1.0], [1.47, 1.19, 1.02]])
    config = configparser.ConfigParser()
    config.read_string("[params]\nsignal_force_weights=1 1 1 1\n[gbsa_reference]\nenabled=yes\nalpha=1\nforce_group=31\n")
    if args.carbon:
        for k,v in dict(radius_mode="fixed", fixed_radius_nm="0.170", screening_scale="0.72", full_engulfment="yes").items():
            config.set("gbsa_reference",k,v)
    if args.backend:
        config.set("gbsa_reference", "backend", args.backend)
    if args.libtorch_executable:
        config.set("gbsa_reference", "libtorch_executable", args.libtorch_executable)
    attr_friction = dict(charge=100.0, sigma=100.0, epsilon=100.0, **{"lambda": 100.0})
    bounds = dict(charge=(-0.5, 0.5), sigma=(0.1, 0.4), epsilon=(0.03, 1.5), **{"lambda": (1, 1)})
    dt_ps = 0.0001

    with tempfile.TemporaryDirectory(prefix="ft_gbsa_plugin_smoke_") as directory:
        handle = add_gbsa_reference_force(system, ghost_indices, attrs, config, directory,
                    sigma_min_nm=0.1, lambda_bounds=((1, 1), (1, 1)))
        metadata = json.loads((Path(directory)/"gbsa_reference_metadata.json").read_text())
        signals = np.stack([attrs[k] for k in ("charge", "epsilon", "sigma")], axis=1)
        energy, expected_force, expected_derivatives = evaluate_model(
            handle.model_path, xyz_nm[ghost_indices], signals,
            backend=metadata["backend"], executable=metadata.get("libtorch_executable"))

        integrator = CustomHybridIntegratorRestrictedChargeVariance(
            3, 0.0, 0.0/unit.picosecond, dt_ps*unit.picoseconds,
            attr_fric_coeffs=attr_friction, attr_bounds=bounds,
            const_charge=0.0, max_charge_variance=0.08)
        platform = mm.Platform.getPlatformByName(args.platform)
        properties = {"CudaPrecision": args.precision} if args.platform == "CUDA" else {}
        context = mm.Context(system, integrator, platform, properties)
        context.setPositions(xyz_nm)
        context.setVelocities(np.zeros_like(xyz_nm))
        state = context.getState(getEnergy=True, getForces=True,
                                 getParameterDerivatives=True, groups={31})
        actual_energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        actual_force = np.array(state.getForces(asNumpy=True).value_in_unit(
                              unit.kilojoules_per_mole/unit.nanometer))[ghost_indices]
        actual_derivatives = np.array([[state.getEnergyParameterDerivatives()[f"{name}_g{i}"]
                                       for name in ("charge", "epsilon", "sigma")]
                                       for i in range(3)])
        np.testing.assert_allclose(actual_energy, float(energy), rtol=2e-4, atol=0.02)
        np.testing.assert_allclose(actual_force, expected_force, rtol=2e-4, atol=0.03)
        np.testing.assert_allclose(actual_derivatives, expected_derivatives, rtol=2e-4, atol=0.03)

        if args.carbon:
            np.testing.assert_allclose(actual_derivatives[:,2], 0.0, rtol=0.0, atol=1e-7)
        # Verify periodic pair images through the actual plugin, not just Torch.
        shifted = xyz_nm.copy(); shifted[3, 0] += 7.9
        context.setPositions(shifted)
        shifted_energy = context.getState(getEnergy=True, getForces=True, groups={31}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        np.testing.assert_allclose(shifted_energy, actual_energy, rtol=2e-4, atol=0.02)
        context.setPositions(xyz_nm)

        # The production integrator reads correction derivatives during its step.
        # At zero temperature there is no random attribute or velocity noise.
        q_expected = attrs["charge"]-dt_ps*actual_derivatives[:, 0]/attr_friction["charge"]
        q_expected -= q_expected.mean()
        sigma_expected = attrs["sigma"]-dt_ps*actual_derivatives[:, 2]/attr_friction["sigma"]
        assert np.all((sigma_expected > 0.1) & (sigma_expected < 0.4))
        assert np.mean(q_expected*q_expected) < 0.08
        integrator.step(1)
        q_after = np.array([context.getParameter(f"charge_g{i}") for i in range(3)])
        sigma_after = np.array([context.getParameter(f"sigma_g{i}") for i in range(3)])
        np.testing.assert_allclose(q_after, q_expected, rtol=2e-4, atol=2e-6)
        np.testing.assert_allclose(sigma_after, sigma_expected, rtol=2e-4, atol=2e-6)
        if np.max(np.abs(q_after-attrs["charge"])) < 1e-7:
            raise AssertionError("No measurable charge response; derivative routing failed")
        summary = dict(radius_mode="fixed" if args.carbon else "sigma", platform=args.platform, precision=args.precision if args.platform == "CUDA" else "Reference",
                       backend=metadata['backend'],
                       torch_or_libtorch_version=metadata.get('torch_version', metadata.get('libtorch_version')),
                       openmm_version=mm.version.version,
                       energy_kJ_mol=float(actual_energy),
                       max_force_error_kJ_mol_nm=float(np.max(np.abs(actual_force-expected_force))),
                       max_attribute_derivative_error=float(np.max(np.abs(actual_derivatives-expected_derivatives))),
                       max_q_step_error_e=float(np.max(np.abs(q_after-q_expected))),
                       max_sigma_step_error_nm=float(np.max(np.abs(sigma_after-sigma_expected))),
                       passed=True)
        print(json.dumps(summary, indent=2))
        del context, integrator


if __name__ == "__main__":
    main()
