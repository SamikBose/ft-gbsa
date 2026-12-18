"""Attach and report the ghost-only reference. Plugin signal order is q, epsilon, sigma;
CSV derivative order remains charge, sigma, epsilon. Attribute weights do not scale Cartesian forces.

Technical reference: docs/plugin_contract.md.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
from typing import Optional

import numpy as np
import openmm as omm
from openmm import unit
from .backend import export_model, resolve_backend

FORCE_NAME = "FT_GBSA_AQUEOUS_REFERENCE"
PARAMETER_FORCE_NAME = "FT_GBSA_PARAMETER_REGISTRY"
MODEL_OPTIONS = {
    "alpha": 1.0,
    "solute_dielectric": 1.0,
    "solvent_dielectric": 78.5,
    "radius_sigma_scale": 0.5612310241546865,
    "radius_offset_nm": 0.0,
    "obc_offset_nm": 0.009,
    "screening_scale": 0.8,
    "surface_coefficient_kj_mol_nm2": 2.25936,
    "probe_radius_nm": 0.14,
    "distance_softening_nm": 1.0e-6,
    "kappa_nm_inv": 0.0,
    "radius_mode": "sigma",
    "fixed_radius_nm": 0.170,
    "full_engulfment": False,
}


@dataclass(frozen=True)
class GBSAHandle:
    """Immutable bookkeeping returned after the correction is attached.

    Attributes
    ----------
    model_path : str
        Absolute path of the run's exported ``gbsa_aqueous_reference.pt``.
    group : int
        OpenMM force group containing only the correction and zero registry.
        Used to isolate correction energy/derivatives for reporting.
    alpha : float
        Nonnegative reference-subtraction weight, already included in the model.
    n_ghosts : int
        Number of continuously parameterized ghost sites.
    box_lengths_nm : tuple of float
        Fixed orthorhombic cell lengths (Lx, Ly, Lz), in nm.

    signal_force_weights : tuple of four floats
        Plugin derivative multipliers in [charge, epsilon, sigma, lambda] order,
        supplied by the driver from [params] signal_force_weights.

    Notes
    -----
    This object is not an OpenMM Force or a cache of instantaneous attributes.
    Dynamics uses the forces on the System and current Context parameters.
    """

    model_path: str
    group: int
    alpha: float
    n_ghosts: int
    box_lengths_nm: tuple
    signal_force_weights: tuple


def remove_force_by_name(system, name, required=False):
    """Remove one named force from a System before rebuilding its Context.

    Parameters
    ----------
    system : openmm.System
        System to mutate; the helper does not reinitialize an existing Context.
    name : str
        Unique name assigned by ``Force.setName``.
    required : bool, optional
        Raise if the force is absent; otherwise return False when absent.

    Returns
    -------
    bool
        True if a force was removed, False if absent and not required.

    Raises
    ------
    ValueError
        Multiple forces have the name, or a required force is absent.

    Notes
    -----
    Removing any force shifts later numeric indices. Looking up the name avoids
    removing GBSA accidentally when the driver rebuilds a stage's LEVI force.
    """
    matches = [i for i, force in enumerate(system.getForces())
               if force.getName() == name]
    if len(matches) > 1:
        raise ValueError(f"Multiple forces named {name!r}")
    if not matches:
        if required:
            raise ValueError(f"No force named {name!r}")
        return False
    system.removeForce(matches[0])
    return True


def _orthorhombic_box_nm(system):
    """Read and validate the fixed cell stored on the OpenMM System.

    Parameters
    ----------
    system : openmm.System
        System whose default periodic box vectors define the initial cell.

    Returns
    -------
    tuple of float
        Three positive orthorhombic lengths in nm, for model construction.

    Raises
    ------
    ValueError
        Vectors are nonfinite, diagonal lengths are nonpositive, or the cell
        has off-diagonal components (triclinic cells are not supported here).

    Notes
    -----
    This reads System defaults, not a dynamically changing Context cell.
    ``GBSAReferenceReporter`` additionally checks the cell during reporting.
    """
    vectors = system.getDefaultPeriodicBoxVectors()
    matrix = np.asarray([v.value_in_unit(unit.nanometers) for v in vectors], dtype=float)
    diagonal = np.diag(matrix)
    if not np.all(np.isfinite(matrix)) or np.any(diagonal <= 0):
        raise ValueError("GBSA reference needs finite positive box lengths")
    if not np.allclose(matrix, np.diag(diagonal), atol=1e-10, rtol=0):
        raise ValueError("This GBSA adapter supports orthorhombic boxes only")
    return tuple(float(x) for x in diagonal)


def add_gbsa_reference_force(system, ghost_indices, initial_attr, config,
                             output_dir, barostat_type="none",
                             lambda_bounds=((1.0, 1.0), (1.0, 1.0)),
                             sigma_min_nm=0.05, mlforce_module=None,
                             signal_force_weights=None):
    """Build, script, save and attach the isolated-ghost aqueous reference.

    Parameters
    ----------
    system : openmm.System
        Existing FT System, modified in place before Context construction.
    ghost_indices : sequence of int
        Global particle indices built by the driver from its configured ghost
        count; their number becomes model n_ghosts. The reviewed CUDA plugin
        requires these to
        be a contiguous terminal block, in increasing order.
    initial_attr : mapping of str to array_like, each shape (N,)
        Initial ``charge`` (e), ``sigma`` (nm), ``epsilon`` (kJ/mol), and
        ``lambda`` (dimensionless). Defaults must match any existing global
        parameters of the same names. Current Context values evolve in MD.
    config : configparser.ConfigParser
        Reads [gbsa_reference] enabled, force_group, backend,
        libtorch_executable and MODEL_OPTIONS. Model
        symbols and physical sources are documented at the top of model.py;
        the input precedence and interface settings are documented in this module.
        Missing section or enabled=no attaches nothing and returns None.
        Individual model parameters and their provenance are documented in
        ``GhostGBSAReference``. Alpha weights the negative aqueous reference;
        it is independent of the LEVI scale and its heating schedule.
    output_dir : str or pathlib.Path
        Run directory. Writes the scripted model and JSON parameter metadata.
        Repeated setup in this directory replaces the generated model files.
    barostat_type : str, optional
        Must be 'none'; the serialized model stores a fixed cell.
    lambda_bounds : array_like, shape (2, 2), optional
        Initial/final lower/upper bounds, all exactly one. This baseline does
        not define a solvation coupling rule for partially activated ghosts.
    sigma_min_nm : float, optional
        Lowest sigma permitted anywhere in the schedule, in nm. Checks that
        its mapped cavity radius exceeds the positive OBC radius offset.
    mlforce_module : module or test double, optional
        Defaults to imported ``mlforce``. Dependency injection is used in
        adapter unit tests; those mocks do not test the compiled plugin.

    signal_force_weights : sequence of four floats, optional
        Driver-parsed [params] signal_force_weights in plugin order
        [charge, epsilon, sigma, lambda]. If omitted, read that required config
        option directly. Values must be finite and nonnegative. No independent
        unit-weight fallback is applied. Nonunit values multiply the plugin
        attribute derivatives, not its energy or Cartesian force.

    Returns
    -------
    GBSAHandle or None
        Reporting metadata after successful setup, or None if disabled.

    Raises
    ------
    ValueError
        Unsupported box/barostat/lambda/indexing; invalid model options or
        attributes; occupied/reserved force group; or duplicate attachment.
        Import/export/plugin errors propagate rather than silently disabling
        the requested correction.

    Notes
    -----
    Adds two Forces: a zero-energy CustomCVForce registering global parameter
    names and derivative slots, and a PyTorchForceE2E evaluating Vcorr. Both
    share the dedicated group (default 31). LEVI remains a separate force.
    The model supplies minus sign/alpha and plugin energy scale is one.
    Attribute weights come from the driver/config. For weight w_a the plugin
    supplies w_a*dV/da, whereas Cartesian forces remain -dV/dx. Only unit
    weights give unmodified partial derivatives of the reported scalar.
    Weighting alone is not a consistent change in thermostat mobility/noise.
    FT's usual constraint/projection operations are applied afterward.

    Positions enter the model in angstrom; signals are [q, LJ epsilon, sigma].
    This is unrelated to dielectric epsilon_in/epsilon_out. Model output is
    kJ/mol; q and sigma derivatives are kJ/mol/e and kJ/mol/nm. LJ epsilon has
    an explicit zero derivative in this baseline. Export occurs once at setup,
    while energy evaluation uses current coordinates and attributes each call.
    Disabling this term preserves the baseline force model, not a guarantee of
    bitwise identical stochastic trajectories or output-file behavior.
    """
    section = "gbsa_reference"
    if not config.has_section(section) or not config.getboolean(section, "enabled", fallback=False):
        return None
    # A section proxy includes inherited DEFAULT keys. Validate only explicitly supplied keys.
    unknown = set(config._sections[section]) - set(MODEL_OPTIONS) - {
        "enabled", "force_group", "backend", "libtorch_executable"}
    if unknown:
        raise ValueError(f"Unknown [{section}] options: {sorted(unknown)}")
    if signal_force_weights is None:
        if not config.has_option("params", "signal_force_weights"):
            raise ValueError("Provide driver signal_force_weights or [params] signal_force_weights")
        signal_force_weights = config.get("params", "signal_force_weights").split()
    try:
        weights = tuple(float(w) for w in signal_force_weights)
    except (TypeError, ValueError) as error:
        raise ValueError("signal_force_weights must contain four finite nonnegative values") from error
    if len(weights) != 4 or not all(math.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("signal_force_weights must contain four finite nonnegative values")
    if str(barostat_type).lower() != "none":
        raise ValueError("GBSA model has a fixed box: use barostat_type=none (NVT)")
    if any("barostat" in f.__class__.__name__.lower() for f in system.getForces()):
        raise ValueError("A barostat is already present; fixed-box GBSA supports NVT only")
    if not np.allclose(np.asarray(lambda_bounds, dtype=float), 1.0, atol=0, rtol=0):
        raise ValueError("This reference supports fixed ghost lambda=1 only")
    ghosts = [int(i) for i in ghost_indices]
    if not ghosts or ghosts != list(range(system.getNumParticles()-len(ghosts), system.getNumParticles())):
        raise ValueError("mlforce_ft CUDA ABI needs a contiguous terminal ghost block")
    for name in ("charge", "sigma", "epsilon", "lambda"):
        values = np.asarray(initial_attr[name], dtype=float)
        if values.shape != (len(ghosts),) or not np.all(np.isfinite(values)):
            raise ValueError(f"initial_attr[{name!r}] must contain {len(ghosts)} finite values")
    if not np.allclose(initial_attr["lambda"], 1.0, atol=0, rtol=0):
        raise ValueError("Initial ghost lambda must equal 1")
    box = _orthorhombic_box_nm(system)
    options = {name: config.getfloat(section, name, fallback=value)
               for name, value in MODEL_OPTIONS.items()
               if name not in ("radius_mode", "full_engulfment")}
    if not all(math.isfinite(value) for value in options.values()):
        raise ValueError("GBSA options must be finite")
    if options["alpha"] < 0:
        raise ValueError("alpha must be nonnegative; the model supplies the minus sign")
    options["radius_mode"] = config.get(section, "radius_mode", fallback="sigma").strip().lower()
    options["full_engulfment"] = config.getboolean(section, "full_engulfment", fallback=False)
    if options["radius_mode"] not in ("sigma", "fixed"):
        raise ValueError("radius_mode must be sigma or fixed")
    min_radius = (options["fixed_radius_nm"] if options["radius_mode"] == "fixed" else
                  options["radius_sigma_scale"] * float(sigma_min_nm) + options["radius_offset_nm"])
    if not math.isfinite(min_radius) or min_radius <= options["obc_offset_nm"]:
        raise ValueError("All allowed sigma values must give cavity radius > obc_offset_nm")
    group = config.getint(section, "force_group", fallback=31)
    if not 0 <= group <= 31:
        raise ValueError("GBSA force_group must be between 0 and 31")
    # LEVI may be absent initially and only added during a later stage.
    # Protect reserved groups even if no corresponding Force exists yet.
    for key, default in (("ghost_ghost_com_group", 27),
                         ("ghost_ghost_nb_group", 28),
                         ("system_ghost_nb_group", 29), ("mlforce_group", 30)):
        if group == config.getint("forces", key, fallback=default):
            raise ValueError(f"GBSA force group {group} is reserved by {key}")
    if any(f.getForceGroup() == group for f in system.getForces()):
        raise ValueError(f"Force group {group} is already in use; choose an unused GBSA group")
    if any(f.getName() in (FORCE_NAME, PARAMETER_FORCE_NAME) for f in system.getForces()):
        raise ValueError("GBSA reference is already attached")

    # Only the selected backend's optional dependencies are loaded at setup.
    backend = resolve_backend(config.get(section, "backend", fallback=None))
    executable = config.get(section, "libtorch_executable", fallback=None)
    if mlforce_module is None:
        import mlforce as mlforce_module
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "gbsa_aqueous_reference.pt"
    backend_metadata = export_model(model_path, len(ghosts), box, options,
                                    backend=backend, executable=executable)

    # Verified in mlforce_ft commit 94b9fa0170376e6aa4811f7f757cf8109b940b9a:
    # openmmapi/include/internal/PyTorchForceImpl.h, class PyTorchForceE2EImpl,
    # getDefaultParameters() returns std::map<std::string, double>().
    # This is source evidence for that revision, not an assumption about every
    # installed plugin version. Register names AND derivative slots explicitly.
    registry = omm.CustomCVForce("0")
    registry.setName(PARAMETER_FORCE_NAME)
    registry.setForceGroup(group)
    for i in range(len(ghosts)):
        for name in ("charge", "epsilon", "sigma", "lambda"):
            parameter = f"{name}_g{i}"
            registry.addGlobalParameter(parameter, float(initial_attr[name][i]))
            registry.addEnergyParameterDerivative(parameter)

    correction = mlforce_module.PyTorchForceE2E(
        file=str(model_path.resolve()),
        particleIndices=mlforce_module.vectori(ghosts),
        signalForceWeights=mlforce_module.vectord(weights),
        scale=1.0, offset=0.0, useLambda=False, useEdges=False,
        useTime=True, useAngstroms=True)
    correction.setName(FORCE_NAME)
    correction.setForceGroup(group)
    # Its periodic flag does not transmit box vectors in the inspected kernel.
    # The model explicitly uses its stored NVT box for minimum-image pairs.
    system.addForce(registry)
    system.addForce(correction)
    metadata = dict(model_options=options, n_ghosts=len(ghosts),
                    ghost_indices=ghosts, box_lengths_nm=box, force_group=group,
                    correction="V=-alpha*(G_GB+G_SA), a design reference",
                    plugin_signal_order=["charge_e", "epsilon_kJ/mol", "sigma_nm"],
                    signal_force_weights=list(weights),
                    plugin_weight_order=["charge", "epsilon", "sigma", "lambda"],
                    plugin_derivatives="weight * dV/dattribute; energy and Cartesian force unweighted",
                    independent_of_levi_scale=True, **backend_metadata,
                    mlforce_ft_head="94b9fa0170376e6aa4811f7f757cf8109b940b9a")
    (directory / "gbsa_reference_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"Added GBSA aqueous-reference DESIGN term: alpha={options['alpha']}, group={group}")
    return GBSAHandle(str(model_path.resolve()), group, options["alpha"], len(ghosts), box, weights)


class GBSAReferenceReporter:
    """Write correction-only energies and attribute derivatives to a CSV file.

    Reporting reads the already attached force; it does not supply integration
    forces. The group includes the GBSA correction and its zero registry only.
    Coordinates and attributes are not saved here; the ten-frame validation
    helper separately captures those for independent numerical recomputation.
    """
    def __init__(self, filename, report_interval, handle):
        """Configure logging without immediately opening the output file.

        Parameters
        ----------
        filename : str or pathlib.Path
            CSV destination. The first report overwrites this path and writes
            a header; later reports from this object append rows.
        report_interval : int
            Positive number of integration steps between reports.
        handle : GBSAHandle
            Correction group, ghost count and fixed box from setup.

        Raises
        ------
        ValueError
            The reporting interval is not positive.
        """
        if int(report_interval) <= 0:
            raise ValueError("report_interval must be positive")
        self.filename = str(filename)
        self.interval = int(report_interval)
        self.handle = handle
        self._initialized = False

    def describeNextReport(self, simulation):
        """Tell OpenMM when to call this reporter and request energy state data.

        Parameters
        ----------
        simulation : openmm.app.Simulation
            Supplies the current integration step.

        Returns
        -------
        tuple
            Legacy reporter API: (steps_until_report, positions, velocities,
            forces, energy). A dedicated group query is made inside report().
        """
        # Tuple ABI supports the OpenMM 8.1.2 setup supplied with this project.
        steps = self.interval - simulation.currentStep % self.interval
        return steps, False, False, False, True

    def report(self, simulation, state):
        """Evaluate the correction group and append one finite-valued CSV row.

        Parameters
        ----------
        simulation : openmm.app.Simulation
            Running Context containing the registered correction force.
        state : openmm.State
            State supplied by OpenMM's reporting API. Not used directly:
            the reporter makes its own correction-group-only query instead.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            The Context cell differs from the box serialized into the model.
        FloatingPointError
            Energy, time or an attribute derivative is nonfinite.

        Notes
        -----
        Requests forces as well as energy and parameter derivatives because
        the reviewed E2E plugin fills derivative storage only during force
        evaluation. Reports step, time (ps), Vcorr (kJ/mol), then positive
        plugin partials w_q*dV/dq, w_sigma*dV/dsigma and w_epsilon*dV/d(epsilon).
        With unit weights these are true energy partial derivatives. Nonunit
        runs use plugin_weighted_dV_d column labels and record weights in metadata.
        They are not the negative attribute forces or post-projection updates.
        """
        # includeForces=True is needed for this plugin's derivative workspace.
        snapshot = simulation.context.getState(getEnergy=True, getForces=True,
                    getParameterDerivatives=True, groups={self.handle.group})
        box = np.asarray([v.value_in_unit(unit.nanometers)
                          for v in snapshot.getPeriodicBoxVectors()], dtype=float)
        if not np.allclose(box, np.diag(self.handle.box_lengths_nm), atol=1e-9, rtol=0):
            raise RuntimeError("Periodic cell changed; fixed-box GBSA reference is invalid")
        derivatives = snapshot.getEnergyParameterDerivatives()
        energy = snapshot.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        values = [simulation.currentStep, snapshot.getTime().value_in_unit(unit.picoseconds), energy]
        headers = ["step", "time_ps", "Vcorr_kJ_per_mol"]
        prefix = "dV_d" if all(w == 1.0 for w in self.handle.signal_force_weights) else "plugin_weighted_dV_d"
        for name in ("charge", "sigma", "epsilon"):
            for i in range(self.handle.n_ghosts):
                parameter = f"{name}_g{i}"
                headers.append(f"{prefix}{parameter}")
                values.append(float(derivatives[parameter]))
        if not all(math.isfinite(float(v)) for v in values):
            raise FloatingPointError("Non-finite GBSA correction energy or derivative")
        with open(self.filename, "a" if self._initialized else "w", newline="") as stream:
            writer = csv.writer(stream)
            if not self._initialized:
                writer.writerow(headers)
                self._initialized = True
            writer.writerow(values)


def append_gbsa_reporter(simulation, handle, filename, report_interval):
    """Attach the CSV reporter to a Simulation if the correction is enabled.

    Parameters
    ----------
    simulation : openmm.app.Simulation
        Simulation whose ``reporters`` list is modified in place.
    handle : GBSAHandle or None
        Setup result. None makes this a no-op for GBSA-disabled controls.
    filename : str or pathlib.Path
        Output CSV path, generally one distinct file per temperature stage.
    report_interval : int
        Positive number of MD integration steps between reports.

    Returns
    -------
    None
    """
    if handle is not None:
        simulation.reporters.append(GBSAReferenceReporter(filename, report_interval, handle))
