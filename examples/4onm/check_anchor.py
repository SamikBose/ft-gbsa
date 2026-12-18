#!/usr/bin/env python3
"""Dependency-light sanity check for the 4ONM Cys87-SG atom index."""
from pathlib import Path
import sys

p = Path(sys.argv[1] if len(sys.argv) > 1 else "inputs/step3_input.pdb")
if not p.exists():
    raise SystemExit(f"Missing {p}")

atom_index = -1
res_index = -1
last_res = None
matches = []
for line in p.read_text().splitlines():
    if not line.startswith(("ATOM  ", "HETATM")):
        continue
    atom_index += 1
    atom = line[12:16].strip()
    resn = line[17:20].strip()
    resid = int(line[22:26])
    segid = line[72:76].strip() if len(line) >= 76 else ""
    key = (segid, resid, resn)
    if key != last_res:
        res_index += 1
        last_res = key
    if resn == "CYS" and resid == 87 and atom == "SG":
        matches.append((atom_index, int(line[6:11]), res_index, segid, line))

if len(matches) != 1:
    raise SystemExit(f"Expected exactly one CYS87 SG; found {len(matches)}: {matches}")
idx, serial, ridx, segid, line = matches[0]
print(f"Cys87-SG: atom_index_0based={idx}; PDB_serial_1based={serial}; topology_residue_index_0based={ridx}; segid={segid}")
print(line)
if idx != 1377:
    print("WARNING: index differs from the supplied CHARMM-GUI build; use the newly printed index, not 1377.")
