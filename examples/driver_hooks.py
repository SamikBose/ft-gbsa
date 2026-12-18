"""Copy these hooks into an FT driver. See README for call sites and units."""
import os
from pathlib import Path

from ft_gbsa.integration import add_gbsa_reference_force, append_gbsa_reporter
from ft_gbsa.validation import run_validation_if_requested


def install(system, ghosts, attrs, config, output, barostat_type, lambda_bounds,
            min_sigma_nm, weights, n_stages):
    """Call once per System, before creating any Context (including minimization)."""
    if os.getenv("FT_GBSA_VALIDATE") == "1":
        target = int(os.getenv("FT_GBSA_VALIDATE_STAGE", "0"))
        if not 0 <= target < n_stages or not config.getboolean(
            "gbsa_reference", "enabled", fallback=False
        ):
            raise ValueError("Validation needs an enabled correction and a valid stage")
    return add_gbsa_reference_force(
        system, ghosts, attrs, config, output, barostat_type=barostat_type,
        lambda_bounds=lambda_bounds, sigma_min_nm=min_sigma_nm,
        signal_force_weights=weights,
    )


def begin_stage(simulation, handle, output, stage, interval):
    """After restoring the state, before stepping each stage (zero-based index)."""
    append_gbsa_reporter(simulation, handle, Path(output)/f"gbsa_{stage}.csv", interval)
    run_validation_if_requested(simulation, handle, output, stage)
