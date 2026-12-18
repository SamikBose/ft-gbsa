"""Production completion records for the example drivers (one directory per replica)."""

import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile


def claim_run(folder, steps):
    """Return False for verified completion; otherwise claim a fresh output directory.

    Preserve incomplete, archived and concurrently running replicas. The launcher
    may have created an input directory and a Slurm log before the driver starts.
    """
    folder = Path(folder)
    marker = folder / "COMPLETE.json"
    if marker.exists():
        record = json.loads(marker.read_text())
        if (
            record.get("stage_steps") == list(steps)
            and record.get("steps_completed") == sum(steps)
            and record.get("stages_completed") == len(steps)
        ):
            return False
        raise RuntimeError(f"Inconsistent completion record: {marker}; inspect the run")
    for entry in folder.iterdir():
        if entry.name != "input" and not (
            entry.is_file() and entry.match("slurm-*.out")
        ):
            raise FileExistsError(
                f"Incomplete or legacy run: {folder}; use a fresh tag, preserving outputs"
            )
    (folder / "STARTED").touch(exist_ok=False)
    return True


def mark_complete(folder, planned, observed):
    """Publish a marker only after all stage integrations have returned successfully."""
    if list(planned) != list(observed) or not planned:
        raise RuntimeError("Completed steps do not match the configured schedule")
    folder = Path(folder)
    record = dict(
        stage_steps=list(planned),
        steps_completed=sum(observed),
        stages_completed=len(observed),
        finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    with NamedTemporaryFile(mode="w", dir=folder, delete=False) as out:
        json.dump(record, out, indent=2)
        out.write("\n")
    Path(out.name).replace(folder / "COMPLETE.json")
