# 0.6.0

- Added production completion tracking and preserved incomplete/legacy directories. STARTED also occurs for validation; only production writes a completion record.
- Added worst absolute/scaled errors, frame numbers and units to PASS.json. No change to comparison.csv or the per-stage production CSV.
- Added reporter, completion, launcher, fixed-carbon/OpenMM and trajectory reconstruction tests. No change to numerical tolerances or energy equations.
- Added offline polar/ACE decomposition and close-pair diagnostics, NumPy demonstration, generic pocket example, CHARMM-GUI helpers, and standalone Word guides.
- Clarified config inheritance, CLI failures and driver provenance. Kept the LibTorch V1 reader for direct users; v0.6.0 writes V2. Retained the --solv overlay and no-Python-torch export route.

# 0.5.0

Config-driven FT-GBSA reference release used by the preceding lab runs. Existing v0.5.0 archives remain separate.
