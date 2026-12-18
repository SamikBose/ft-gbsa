"""Reconstruct ghost-only hydration on synchronized production DCD/H5 reports.

Inputs must be from the same replica, stage, particle order and report schedule.
The ON check uses the named correction column; the OFF reference is counterfactual.
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .reference_numpy import components


def evaluate(x, q, sigma, settings, cutoff):
    """Compute the reference and assembly diagnostics; lengths nm, charges e."""
    result = components(x, q, sigma, settings)
    box = np.asarray(settings["box_lengths_nm"])

    def mi(d):
        return d - box * np.rint(d / box)

    u = mi(x - x[0])
    d = mi(x[:, None] - x[None, :])
    centered = u - u.mean(axis=0)
    # A single compact image is needed for Rg and charge separation.
    compact_image = np.allclose(u[:, None] - u[None, :], d, atol=1e-7)
    dist = np.linalg.norm(d, axis=2)
    np.fill_diagonal(dist, np.inf)
    pairs = np.argwhere(np.triu((q[:, None] * q[None, :] < 0) & (dist <= cutoff), 1))
    ratio = result["born_radii_nm"] / result["cavity_radii_nm"]
    row = dict(
        Gpolar_kj_mol=result["polar_kj_mol"],
        GACE_kj_mol=result["sa_kj_mol"],
        Vcorr_kj_mol=result["correction_kj_mol"],
        mean_B_over_a=ratio.mean(),
        max_B_over_a=ratio.max(),
        total_abs_charge_e=abs(q).sum(),
        net_charge_e=q.sum(),
        Rg_nm=np.sqrt((centered**2).sum(axis=1).mean()) if compact_image else "",
        centered_dipole_e_nm=np.linalg.norm(q @ centered) if compact_image else "",
        median_nearest_nm=np.median(dist.min(axis=1)) if len(q) > 1 else "",
        opposite_close_pairs=len(pairs),
    )
    contacts = [
        (int(i), int(j), dist[i, j], q[i], q[j], sigma[i], sigma[j]) for i, j in pairs
    ]
    return row, contacts


def main(argv=None):
    """Create a new analysis directory; COMPLETE.json identifies successful output."""
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dcd", "top", "h5", "metadata", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--on-csv", type=Path)
    g.add_argument("--counterfactual", action="store_true")
    p.add_argument("--cutoff-nm", type=float, default=0.20)
    p.add_argument(
        "--match-atol",
        type=float,
        default=0.05,
        help="ON reconstruction tolerance in kJ/mol (DCD coordinates are rounded)",
    )
    a = p.parse_args(argv)
    import h5py
    import mdtraj as md

    if (
        not np.isfinite([a.cutoff_nm, a.match_atol]).all()
        or a.cutoff_nm <= 0
        or a.match_atol < 0
    ):
        p.error("invalid cutoff or tolerance")
    m = json.loads(a.metadata.read_text())
    ids = m["ghost_indices"]
    n = len(ids)
    settings = {**m["model_options"], "box_lengths_nm": m["box_lengths_nm"]}
    nat = md.load_topology(str(a.top)).n_atoms
    if n < 1 or n != m["n_ghosts"] or ids != list(range(nat - n, nat)):
        raise ValueError("Metadata/topology ghost layout mismatch")
    records = None
    if a.on_csv:
        with a.on_csv.open() as f:
            records = list(csv.DictReader(f))
        steps = np.array([int(r["step"]) for r in records])
        if len(steps) > 1 and (
            np.diff(steps)[0] <= 0 or not np.all(np.diff(steps) == np.diff(steps)[0])
        ):
            raise ValueError("Irregular correction report steps")
    with h5py.File(a.h5) as h:
        gh = h["global_variables"]
        if set(gh) != set(map(str, range(n))):
            raise ValueError("H5 ghost count/order mismatch")
        arr = lambda key: np.stack(
            [gh[str(i)][key][:].reshape(-1) for i in range(n)], axis=1
        )
        q, s = arr("charge"), arr("sigma")
        if (
            q.shape != s.shape
            or len(q) == 0
            or records is not None
            and len(q) != len(records)
        ):
            raise ValueError("H5 or correction report count mismatch")
        if (
            records is not None
            and "step" in h
            and not np.array_equal(h["step"][:].reshape(-1), steps)
        ):
            raise ValueError("H5 and correction steps do not match")
    a.out.mkdir(parents=True, exist_ok=False)
    with (
        (a.out / "components.csv").open("w", newline="") as f,
        (a.out / "close_pairs.csv").open("w", newline="") as pf,
    ):
        pw = csv.writer(pf)
        pw.writerow(
            [
                "frame",
                "ghost_i",
                "ghost_j",
                "r_nm",
                "qi_e",
                "qj_e",
                "sigma_i_nm",
                "sigma_j_nm",
            ]
        )
        k = 0
        worst = 0.0
        for chunk in md.iterload(
            str(a.dcd), top=str(a.top), atom_indices=np.asarray(ids), chunk=20
        ):
            if (
                chunk.unitcell_lengths is None
                or not np.allclose(
                    chunk.unitcell_lengths, m["box_lengths_nm"], rtol=1e-5
                )
                or not np.allclose(chunk.unitcell_angles, 90, atol=1e-3)
            ):
                raise ValueError("DCD cell missing or mismatched")
            for x in chunk.xyz:
                if k >= len(q):
                    raise ValueError("More DCD frames than H5 records")
                row, pairs = evaluate(
                    x.astype(float), q[k], s[k], settings, a.cutoff_nm
                )
                row = {
                    "frame": k,
                    "kind": "applied" if records is not None else "counterfactual",
                    **row,
                }
                if records is not None:
                    logged = float(records[k]["Vcorr_kJ_per_mol"])
                    delta = abs(row["Vcorr_kj_mol"] - logged)
                    if not np.isfinite(delta) or delta > a.match_atol:
                        raise ValueError(
                            f"Frame {k}: correction mismatch {delta} kJ/mol; check alignment, metadata and DCD precision"
                        )
                    row.update(
                        step=steps[k], logged_kj_mol=logged, abs_error_kj_mol=delta
                    )
                    worst = max(worst, delta)
                if k == 0:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                pw.writerows((k, *v) for v in pairs)
                k += 1
        if k != len(q):
            raise ValueError("DCD/H5 frame count mismatch")
    (a.out / "COMPLETE.json").write_text(
        json.dumps(
            dict(
                frames=k,
                alpha=settings["alpha"],
                cutoff_nm=a.cutoff_nm,
                max_abs_error_kj_mol=worst if records is not None else None,
                metadata=str(a.metadata.resolve()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
