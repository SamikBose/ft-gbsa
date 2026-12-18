"""Build the optional exporter, preview a config, run locally or submit to Slurm.

Relative input, driver and model paths start at the config's directory. A
replacement solvation file resolves its helper relative to itself. Each job gets
a private resolved.cfg; the launcher never replaces an existing run directory.
"""

import argparse
import configparser
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


def resolve(base, value):
    """Resolve user paths relative to their configuration file."""
    return (base / Path(value).expanduser()).resolve()


def read_config(path, overlay=None):
    """Replace only the GBSA section when a separate correction file is supplied."""
    cfg = configparser.ConfigParser()
    with path.open() as f:
        cfg.read_file(f)
    if overlay:
        extra = configparser.ConfigParser()
        with overlay.open() as f:
            extra.read_file(f)
        if extra.sections() != ["gbsa_reference"] or extra.defaults():
            raise ValueError("The separate file must contain only [gbsa_reference]")
        cfg["gbsa_reference"] = dict(extra["gbsa_reference"])
        key = "libtorch_executable"
        if extra.has_option("gbsa_reference", key):
            cfg["gbsa_reference"][key] = str(
                resolve(overlay.parent, extra["gbsa_reference"][key])
            )
    return cfg


def build(root, target):
    """Compile only the optional LibTorch exporter, using the installed sources."""
    native = Path(__file__).resolve().parent / "native"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(native),
            "-B",
            str(target),
            "-DTorch_DIR=" + str(root / "share/cmake/Torch"),
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(target), "--parallel", "2"], check=True)
    print(target / "ft_gbsa_libtorch")


def jobs(args):
    """Prepare a frozen input for each replica and execute or submit it."""
    path = args.config.resolve()
    base = path.parent
    cfg = read_config(path, args.solv)
    run = cfg["run"]
    allowed = {
        "driver",
        "model_path",
        "tag",
        "force_scale",
        "replicas",
        "validation_stage",
        "libtorch_root",
        "extension_lib",
    }
    unknown_run = set(cfg._sections["run"]) - allowed
    if unknown_run:
        raise ValueError(f"Unknown run settings: {sorted(unknown_run)}")
    driver = resolve(base, run["driver"])
    model = resolve(base, run["model_path"])
    scale = run.getfloat("force_scale", 1.0)
    count = run.getint("replicas", 1)
    stage = run.getint("validation_stage", 0)
    if count < 1 or not math.isfinite(scale):
        raise ValueError("Need positive replicas and a finite LEVI scale")
    enabled = cfg.getboolean("gbsa_reference", "enabled", fallback=False)
    if enabled and driver.name == "anchor_before.py":
        raise ValueError("The historical driver ignores GBSA. Select anchor_after.py")
    if args.validate and (
        not enabled or not 0 <= stage < len(cfg["md"]["temperatures"].split())
    ):
        raise ValueError("Validation requires enabled GBSA and a valid stage")
    tag = run["tag"]
    if not tag or Path(tag).name != tag or tag in (".", ".."):
        raise ValueError("Use a single directory name for tag")
    if args.validate:
        tag += "_validation"
    out = resolve(base, cfg["paths"]["output_base_folder"])
    inputs = resolve(base, cfg["paths"]["inputs_path"])
    cfg["paths"].update(output_base_folder=str(out), inputs_path=str(inputs))
    env = os.environ.copy()
    env["FT_GBSA_VALIDATE"] = "1" if args.validate else "0"
    env["FT_GBSA_VALIDATE_STAGE"] = str(stage)
    lib = Path(sys.prefix) / "lib"
    dirs = [lib, lib / "plugins"]
    if run.get("extension_lib"):
        dirs.append(resolve(base, run["extension_lib"]))
    if run.get("libtorch_root"):
        dirs.append(resolve(base, run["libtorch_root"]) / "lib")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(p) for p in dirs]
        + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
    )
    files = [driver, model]
    for key in ("psf_name", "pdb_name", "rst_name", "toppar_str_name"):
        if cfg.get("inputs", key, fallback=""):
            files.append(inputs / cfg["inputs"][key])
    if enabled:
        g = cfg["gbsa_reference"]
        if "libtorch_executable" in g:
            exe = resolve(base, g["libtorch_executable"])
            g["libtorch_executable"] = str(exe)
            if g.get("backend", "").lower() == "libtorch":
                files.append(exe)
                if args.action != "plan" and not os.access(exe, os.X_OK):
                    raise ValueError(f"Build or correct the native executable: {exe}")
        print("GBSA ON:", dict(g))
    else:
        print("GBSA OFF")
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        if args.action != "plan":
            raise FileNotFoundError(", ".join(missing))
        print("Missing on this machine:", ", ".join(missing))
    ids = (
        [args.replica]
        if args.replica is not None
        else ([0] if args.validate else range(count))
    )
    if any(i < 0 or i >= count for i in ids):
        raise ValueError("Replica index outside configured range")
    print(
        f"Driver: {driver}\nLEVI: {model} (scale {scale})\nValidation: {args.validate}"
    )
    for i in ids:
        dest = out / tag / f"run{i}"
        print(f"Replica {i}: {dest}")
        if dest.exists() and args.action != "plan":
            raise FileExistsError(f"Use a fresh tag or replica: {dest}")
    if args.action == "plan":
        return
    for i in ids:
        dest = out / tag / f"run{i}"
        dest.mkdir(parents=True, exist_ok=False)
        # The original driver expects a bare filename. Use a private working
        # directory so queued jobs cannot see subsequent edits to the config.
        work = dest / "input"
        work.mkdir()
        with (work / "resolved.cfg").open("w") as f:
            cfg.write(f)
        cmd = [
            sys.executable,
            "-u",
            str(driver),
            str(i),
            "resolved.cfg",
            str(model),
            tag,
            str(scale),
        ]
        if args.action == "submit":
            s = cfg["slurm"]
            cmd = [
                "sbatch",
                "--parsable",
                "--export=ALL",
                f"--job-name={tag}_{i}",
                "--partition=" + s["partition"],
                "--gres=" + s["gres"],
                "--cpus-per-gpu=" + s["cpus_per_gpu"],
                "--time=" + s["walltime"],
                "--output=" + str(dest / "slurm-%j.out"),
                "--wrap",
                shlex.join(cmd),
            ]
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=work, env=env, check=True)


def main(argv=None):
    """CLI entry point; no OpenMM or Torch import on the submission node."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build", help="Compile the optional native exporter")
    b.add_argument("libtorch_root", type=Path)
    b.add_argument("--out", type=Path, default=Path("build-libtorch"))
    for name, help_text in [
        ("plan", "Preview paths and conditions without writing"),
        ("run", "Run locally, sequentially"),
        ("submit", "Submit one Slurm job per replica"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("config", type=Path)
        p.add_argument(
            "--solv", type=Path, help="Replace [gbsa_reference] from a separate file"
        )
        p.add_argument(
            "--validate",
            action="store_true",
            help="Ten-step check in a separate tag; defaults to replica 0",
        )
        p.add_argument("--replica", type=int, help="Only this zero-based replica")
    args = parser.parse_args(argv)
    try:
        if args.action == "build":
            build(args.libtorch_root.resolve(), args.out.resolve())
        else:
            jobs(args)
    except subprocess.CalledProcessError as exc:
        print(
            f"Execution failed (child status {exc.returncode}): {shlex.join(map(str, exc.cmd))}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    except (FileExistsError, FileNotFoundError, ValueError, KeyError, configparser.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
