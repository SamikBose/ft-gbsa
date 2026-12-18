"""Build and independently check GBSA models through Python Torch or LibTorch.

The ``libtorch`` backend calls a small C++ executable linked to the same
LibTorch installation as mlforce_ft. Python only writes settings and launches
the builder at setup. The resulting .pt file has the existing forward_scale
interface; mlforce_ft performs MD energy/gradient evaluations in process.
There is no per-step subprocess or Python force callback.

``evaluate_model`` is a diagnostic helper, not an MD implementation. In
LibTorch mode its subprocess evaluates the saved module and autograd using
float32 input tensors and float64 internal arithmetic. Validation compares
these outputs and actual plugin outputs to independent NumPy equations.

backend=python preserves the earlier path and requires the optional Python
torch dependency. backend=libtorch never imports Python torch. Selection is
explicit; failures never silently switch numerical backends. Both use the
same physical parameters documented in model.py. Native sources are shipped
in ft_gbsa/native and compiled by the user's C++ compiler/CMake against their
existing LibTorch (not bundled with this package).
"""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

MODEL_KEYS = (
    "alpha", "solute_dielectric", "solvent_dielectric", "radius_sigma_scale",
    "radius_offset_nm", "obc_offset_nm", "screening_scale",
    "surface_coefficient_kj_mol_nm2", "probe_radius_nm",
    "distance_softening_nm", "kappa_nm_inv",
)


# Numeric protocol keys retain their historical order. V2 appends radius-mode flag,
# fixed radius in nm, and complete-engulfment flag, in that order.
PILOT_DEFAULTS = {"radius_mode": "sigma", "fixed_radius_nm": 0.170, "full_engulfment": False}


def resolve_backend(backend=None):
    """Return explicit selection, then FT_GBSA_BACKEND, then legacy 'python'."""
    name = str(backend or os.environ.get("FT_GBSA_BACKEND", "python")).lower()
    if name not in ("python", "libtorch"):
        raise ValueError("GBSA backend must be 'python' or 'libtorch'")
    return name


def resolve_executable(executable=None):
    """Resolve an executable argument/env/PATH entry; do not infer library paths.

    FT_GBSA_LIBTORCH_EXECUTABLE supplies the default. The executable must be
    built with ft_gbsa/native/CMakeLists.txt; a LibTorch directory is not itself
    an executable. Returning an absolute path also makes metadata unambiguous.
    """
    candidate = str(executable or os.environ.get(
        "FT_GBSA_LIBTORCH_EXECUTABLE", "ft_gbsa_libtorch"))
    found = shutil.which(os.path.expanduser(candidate))
    if found is None:
        raise FileNotFoundError(
            "Cannot find ft_gbsa_libtorch. Build ft_gbsa/native against your "
            "LibTorch, then set libtorch_executable in [gbsa_reference] or "
            "FT_GBSA_LIBTORCH_EXECUTABLE. See README.md.")
    return str(Path(found).resolve())


def _run(executable, *args):
    """Run a native setup/diagnostic command without a shell; expose failures."""
    result = subprocess.run([executable, *map(str, args)], text=True,
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"LibTorch {args[0]} failed (exit {result.returncode}):\n"
                           f"{result.stderr}\n{result.stdout}")
    return result.stdout


def _validate(n_ghosts, box_lengths_nm, options):
    """Check the same constructor domains for both model-building routes."""
    if n_ghosts < 1 or int(n_ghosts) != n_ghosts:
        raise ValueError("n_ghosts must be a positive integer")
    if len(box_lengths_nm) != 3 or not all(
            math.isfinite(float(x)) and x > 0 for x in box_lengths_nm):
        raise ValueError("Use three finite positive box lengths")
    if set(options) != set(MODEL_KEYS) | set(PILOT_DEFAULTS):
        raise ValueError("Missing or unknown model settings")
    if options["radius_mode"] not in ("sigma", "fixed") or not isinstance(options["full_engulfment"], bool):
        raise ValueError("Expected radius_mode sigma or fixed and boolean full_engulfment")
    if not all(math.isfinite(float(options[k])) for k in (*MODEL_KEYS, "fixed_radius_nm")):
        raise ValueError("Model options must be finite")
    for key in ("solute_dielectric", "solvent_dielectric", "radius_sigma_scale",
                "obc_offset_nm", "distance_softening_nm"):
        if options[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if options["radius_mode"] == "fixed" and options["fixed_radius_nm"] <= options["obc_offset_nm"]:
        raise ValueError("fixed_radius_nm must exceed obc_offset_nm")
    for key in ("alpha", "surface_coefficient_kj_mol_nm2", "probe_radius_nm", "kappa_nm_inv"):
        if options[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    if not 0 < options["screening_scale"] <= 1:
        raise ValueError("screening_scale must be in (0,1]")


def export_model(model_path, n_ghosts, box_lengths_nm, options,
                 backend=None, executable=None):
    """Atomically export the run-specific module and return backend provenance.

    Parameters are fully specified by the adapter, including the System box
    and driver ghost count. Native export calls Module.define and Module.save;
    it neither traces a sample geometry nor embeds initial charges/sigma.
    Thus current positions/attributes and their derivatives remain dynamic.
    """
    backend = resolve_backend(backend)
    options = {**PILOT_DEFAULTS, **options}
    _validate(n_ghosts, box_lengths_nm, options)
    path = Path(model_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary files permit independent setup processes; each run
    # must nevertheless use its own output directory, as with the old adapter.
    with tempfile.TemporaryDirectory(prefix="gbsa_export_", dir=path.parent) as tmp:
        output = Path(tmp)/"model.pt"
        if backend == "python":
            import torch
            from .model import GhostGBSAReference
            model = GhostGBSAReference(n_ghosts=n_ghosts,
                                      box_lengths_nm=box_lengths_nm, **options).eval()
            torch.jit.save(torch.jit.script(model), str(output))
            metadata = {"backend": backend, "torch_version": torch.__version__}
        else:
            exe = resolve_executable(executable)
            metadata = json.loads(_run(exe, "info"))
            metadata.update(backend=backend, libtorch_executable=exe)
            if metadata.get("settings_protocol", 1) < 2:
                raise RuntimeError("Outdated LibTorch exporter. Rebuild ft_gbsa/native from this package (settings protocol V2).")
            values = [n_ghosts, *box_lengths_nm, *(options[k] for k in MODEL_KEYS),
                      int(options["radius_mode"] == "fixed"), options["fixed_radius_nm"],
                      int(options["full_engulfment"])]
            settings = Path(tmp)/"settings.txt"
            settings.write_text("FT_GBSA_V2\n" + "\n".join(format(v, ".17g") for v in values) + "\n")
            source = Path(__file__).parent/"native"/"gbsa_methods.ts"
            _run(exe, "export", source, settings, output)
        output.replace(path)
    return metadata


def evaluate_model(model_path, positions_nm, signals, backend=None, executable=None):
    """Return scalar, Cartesian forces and raw attribute partials for validation.

    positions_nm is (N,3); signals is (N,3) in [q_e, epsilon_kJ/mol, sigma_nm]
    order. The model receives angstrom coordinates. Outputs are energy kJ/mol,
    forces kJ/mol/nm and partials in each attribute's native units. No signal
    weights are applied here. Only this diagnostic runs an external evaluator;
    MD itself uses mlforce_ft's compiled in-process evaluation.
    """
    backend = resolve_backend(backend)
    x = np.asarray(positions_nm, dtype=float)
    s = np.asarray(signals, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or s.shape != x.shape:
        raise ValueError("positions and signals must both have shape (N,3)")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(s)):
        raise ValueError("Input positions and signals must be finite")
    if backend == "python":
        import torch
        model = torch.jit.load(str(model_path), map_location="cpu")
        xt = torch.tensor(x*10, dtype=torch.float32, requires_grad=True)
        st = torch.tensor(s, dtype=torch.float32, requires_grad=True)
        energy = model.forward_scale(xt, st, torch.zeros(len(x), dtype=torch.int64), torch.zeros(1))
        dx, ds = torch.autograd.grad(energy, (xt, st))
        return float(energy.detach()), -10*dx.detach().numpy(), ds.detach().numpy()
    exe = resolve_executable(executable)
    with tempfile.TemporaryDirectory(prefix="gbsa_evaluate_") as tmp:
        source, output = Path(tmp)/"frame.txt", Path(tmp)/"result.json"
        with source.open("w") as stream:
            stream.write(f"FT_GBSA_FRAME_V1\n{len(x)}\n")
            np.savetxt(stream, np.column_stack((x*10, s)), fmt="%.17g")
        _run(exe, "evaluate", Path(model_path).resolve(), source, output)
        result = json.loads(output.read_text())
    energy = float(result["energy_kj_mol"])
    force = np.asarray(result["forces_kj_mol_nm"], dtype=float).reshape(x.shape)
    derivatives = np.asarray(result["derivatives"], dtype=float).reshape(s.shape)
    if not math.isfinite(energy) or not np.all(np.isfinite(force)) or not np.all(np.isfinite(derivatives)):
        raise FloatingPointError("Nonfinite LibTorch evaluation")
    return energy, force, derivatives
