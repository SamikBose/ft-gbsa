"""Independent scalar-loop reference for the supplied FT OBC2/ACE model.

Only Python's standard library and NumPy are imported. No Torch, OpenMM or
production-model code is imported or evaluated. Distances and sigma are nm,
charges numerical elementary-charge units, and energies kJ/mol. ACE denotes
the OBC surface-area surrogate, NOT geometric solvent-accessible surface area.

The reference checks numerical implementation, not correction efficacy or a
binding/hydration free-energy estimate from a few MD frames. Attribute partial
derivatives are unprojected; the FT integrator's charge/variance constraints
are a separate operation.
"""

import math
from collections.abc import Mapping

import numpy as np


DEFAULT_SETTINGS = {
    "box_lengths_nm": (7.9, 7.9, 7.9),
    "alpha": 1.0,
    "solute_dielectric": 1.0,
    "solvent_dielectric": 78.5,
    "radius_sigma_scale": 0.5612310241546865,
    "radius_offset_nm": 0.0,
    "obc_offset_nm": 0.009,
    "screening_scale": 0.8,
    "surface_coefficient_kj_mol_nm2": 28.3919551 / (4.0 * math.pi),
    "probe_radius_nm": 0.14,
    "distance_softening_nm": 1.0e-6,
    "kappa_nm_inv": 0.0,
    "radius_mode": "sigma",
    "fixed_radius_nm": 0.170,
    "full_engulfment": False,
}
COULOMB_KJ_MOL_NM = 138.935485


def _prepare(x_nm, q, sigma, settings):
    values = dict(DEFAULT_SETTINGS)
    if settings is not None:
        if not isinstance(settings, Mapping):
            raise TypeError("settings must be a mapping or None")
        unknown = set(settings) - set(values)
        if unknown:
            raise ValueError(f"Unknown model settings: {sorted(unknown)}")
        values.update(settings)
    x = np.asarray(x_nm, dtype=np.float64)
    charges = np.asarray(q, dtype=np.float64)
    sizes = np.asarray(sigma, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or x.shape[0] == 0:
        raise ValueError("x_nm must have shape (n_ghosts,3) with n_ghosts > 0")
    if charges.shape != (len(x),) or sizes.shape != (len(x),):
        raise ValueError("q and sigma must each have shape (n_ghosts,)")
    if not all(np.all(np.isfinite(a)) for a in (x, charges, sizes)):
        raise ValueError("Positions, charges and sigma must be finite")
    box = np.asarray(values["box_lengths_nm"], dtype=float)
    if box.shape != (3,) or not np.all(np.isfinite(box)) or np.any(box <= 0):
        raise ValueError("Use three positive fixed orthorhombic box lengths")
    values["box_lengths_nm"] = box
    if values["radius_mode"] not in ("fixed", "sigma"):
        raise ValueError("radius_mode must be fixed or sigma")
    if not isinstance(values["full_engulfment"], bool):
        raise ValueError("full_engulfment must be a boolean")
    for name in set(values) - {"box_lengths_nm", "radius_mode", "full_engulfment"}:
        values[name] = float(values[name])
        if not math.isfinite(values[name]):
            raise ValueError(f"Setting {name} must be finite")
    for name in ("solute_dielectric", "solvent_dielectric", "radius_sigma_scale",
                 "obc_offset_nm", "distance_softening_nm"):
        if values[name] <= 0:
            raise ValueError(f"Setting {name} must be positive")
    for name in ("alpha", "surface_coefficient_kj_mol_nm2", "probe_radius_nm", "kappa_nm_inv"):
        if values[name] < 0:
            raise ValueError(f"Setting {name} must be nonnegative")
    if not 0 < values["screening_scale"] <= 1:
        raise ValueError("screening_scale must lie in (0,1]")
    cavity = (np.full_like(sizes, values["fixed_radius_nm"]) if values["radius_mode"] == "fixed"
              else values["radius_sigma_scale"] * sizes + values["radius_offset_nm"])
    if np.any(cavity <= values["obc_offset_nm"]):
        raise ValueError("Every mapped cavity radius must exceed obc_offset_nm")
    return x, charges, sizes, values, cavity


def components(x_nm, q, sigma, settings=None):
    """Evaluate direct OBC2/ACE equations and the negative reference correction.

    Returns a dict with polar, SA, total-hydration and correction energies,
    Born/cavity radii, descreening integrals and analytic charge derivatives.
    All calculations use scalar ordered descreening loops and unordered
    electrostatic pairs, independently of the production tensor operations.
    """
    x, charges, sizes, v, cavity = _prepare(x_nm, q, sigma, settings)
    count = len(x)
    offset = cavity - v["obc_offset_nm"]
    scaled = v["screening_scale"] * offset
    pair_distance = np.zeros((count, count), dtype=float)
    descreen = np.zeros(count, dtype=float)
    delta_sq = v["distance_softening_nm"] ** 2
    box = v["box_lengths_nm"]
    for i in range(count):
        for j in range(i + 1, count):
            displacement = x[i] - x[j]
            # NumPy rint and Torch round both use nearest-even tie handling.
            displacement = displacement - box * np.rint(displacement / box)
            distance = math.sqrt(float(np.dot(displacement, displacement)) + delta_sq)
            pair_distance[i, j] = pair_distance[j, i] = distance

    for i in range(count):
        integrals = []
        for j in range(count):
            if i == j:
                continue
            r = pair_distance[i, j]
            sj = scaled[j]
            if r + sj < offset[i]:
                continue  # select(step(r+sr_j-or_i), expression, 0)
            lower = max(float(offset[i]), abs(r - sj))
            upper = r + sj
            integral = 0.5 * (
                1.0 / lower - 1.0 / upper
                + 0.25 * (r - sj * sj / r)
                * (1.0 / (upper * upper) - 1.0 / (lower * lower))
                + 0.5 * math.log(lower / upper) / r
            )
            if v["full_engulfment"] and offset[i] < sj - r:
                # Integrate the complete shells from o_i to s_j-r.
                integral += 1.0 / offset[i] - 1.0 / lower
            integrals.append(integral)
        descreen[i] = math.fsum(integrals)

    born = np.empty(count, dtype=float)
    for i in range(count):
        psi = offset[i] * descreen[i]
        denominator = 1.0 / offset[i] - math.tanh(
            psi - 0.8 * psi * psi + 4.85 * psi * psi * psi) / cavity[i]
        born[i] = 1.0 / denominator

    inverse_in = 1.0 / v["solute_dielectric"]
    inverse_out = 1.0 / v["solvent_dielectric"]
    kappa = v["kappa_nm_inv"]
    polar_terms = []
    d_polar_dq = np.zeros(count, dtype=float)
    for i in range(count):
        screening = inverse_in - math.exp(-kappa * born[i]) * inverse_out
        prefactor = COULOMB_KJ_MOL_NM * screening / born[i]
        polar_terms.append(-0.5 * prefactor * charges[i] ** 2)
        d_polar_dq[i] = -prefactor * charges[i]
    for i in range(count):
        for j in range(i + 1, count):
            r = pair_distance[i, j]
            bb = born[i] * born[j]
            kernel = math.sqrt(r * r + bb * math.exp(-r * r / (4.0 * bb)))
            screening = inverse_in - math.exp(-kappa * kernel) * inverse_out
            prefactor = COULOMB_KJ_MOL_NM * screening / kernel
            polar_terms.append(-prefactor * charges[i] * charges[j])
            d_polar_dq[i] -= prefactor * charges[j]
            d_polar_dq[j] -= prefactor * charges[i]
    polar = math.fsum(polar_terms)
    sa_terms = [4.0 * math.pi * v["surface_coefficient_kj_mol_nm2"]
                * (cavity[i] + v["probe_radius_nm"]) ** 2
                * (cavity[i] / born[i]) ** 6 for i in range(count)]
    sa = math.fsum(sa_terms)
    hydration = polar + sa
    correction = -v["alpha"] * hydration
    if not all(math.isfinite(z) for z in (polar, sa, hydration, correction)):
        raise FloatingPointError("Nonfinite direct OBC2/ACE result")
    return {
        "polar_kj_mol": polar,
        "sa_kj_mol": sa,
        "hydration_kj_mol": hydration,
        "correction_kj_mol": correction,
        "born_radii_nm": born,
        "cavity_radii_nm": cavity,
        "descreening_integral_inverse_nm": descreen,
        "dGpolar_dq_kj_mol_e": d_polar_dq,
        "dV_dq_kj_mol_e": -v["alpha"] * d_polar_dq,
        "dV_depsilon": np.zeros(count),
    }


def finite_differences(x_nm, q, sigma, settings=None, site_indices=None,
                       position_step_nm=1.0e-5, charge_step_e=1.0e-5,
                       sigma_step_nm=1.0e-6):
    """Central finite differences of Vcorr, recomputing Born radii each time.

    By default all sites and coordinate components are checked. Unchecked
    sites contain NaN when site_indices selects a subset. Steps must remain
    inside the allowed radius domain and away from piecewise boundaries.
    Repeat with half steps to assess stability when a gradient disagrees.
    No charge-neutrality or variance projection is applied to these partials.
    Cartesian forces are the negative coordinate derivatives, in kJ/mol/nm.
    To compare with a plugin gradient w.r.t. angstrom inputs, multiply the
    coordinate derivative by 0.1; OpenMM force buffers use the nm convention.
    """
    x, charges, sizes, _, _ = _prepare(x_nm, q, sigma, settings)
    for step in (position_step_nm, charge_step_e, sigma_step_nm):
        if not math.isfinite(step) or step <= 0:
            raise ValueError("Finite-difference steps must be positive and finite")
    sites = list(range(len(x))) if site_indices is None else list(site_indices)
    if len(set(sites)) != len(sites) or any(
            not isinstance(i, (int, np.integer)) or not 0 <= i < len(x) for i in sites):
        raise ValueError("site_indices must contain unique valid integer indices")
    dx = np.full_like(x, np.nan)
    dq = np.full_like(charges, np.nan)
    ds = np.full_like(sizes, np.nan)

    def energy(xv, qv, sv):
        return components(xv, qv, sv, settings)["correction_kj_mol"]

    for i in sites:
        for axis in range(3):
            plus, minus = x.copy(), x.copy()
            plus[i, axis] += position_step_nm
            minus[i, axis] -= position_step_nm
            dx[i, axis] = (energy(plus, charges, sizes) - energy(minus, charges, sizes)) / (2 * position_step_nm)
        plus, minus = charges.copy(), charges.copy()
        plus[i] += charge_step_e
        minus[i] -= charge_step_e
        dq[i] = (energy(x, plus, sizes) - energy(x, minus, sizes)) / (2 * charge_step_e)
        plus, minus = sizes.copy(), sizes.copy()
        plus[i] += sigma_step_nm
        minus[i] -= sigma_step_nm
        ds[i] = (energy(x, charges, plus) - energy(x, charges, minus)) / (2 * sigma_step_nm)
    return {
        "dV_dx_kj_mol_nm": dx,
        "forces_kj_mol_nm": -dx,
        "dV_dq_kj_mol_e": dq,
        "dV_dsigma_kj_mol_nm": ds,
        "dV_depsilon": np.zeros_like(charges),
    }
