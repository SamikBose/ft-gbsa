## Add to an existing simulation driver

Requirements: fixed orthorhombic box (cubic is fine), NVT, lambda fixed to 1 throughout, one compact ghost assembly, ordered contiguous ghosts at the end of the particle list. The model stores the System box at export. Do not change it on restart. Rebuild for a different box, ghost count or parameter set.

As a shorter alternative to the fully inlined example (do not use both), copy [driver_hooks.py](../examples/driver_hooks.py) beside the driver. The names below illustrate the anchor-ghost driver; supply the corresponding objects in other drivers.

```python
from driver_hooks import install, begin_stage

# Once, after setting the System box and creating ghosts, BEFORE any Context.
handle = install(
    system, ghost_particle_idxs, init_attr, config, OUTPUTS_PATH,
    BAROSTAT_TYPE, TMP_BOUNDS["lambda"], min(TMP_BOUNDS["sigma"][0]),
    sf_weights, len(TEMPERATURES),
)

# Inside the stage loop, AFTER creating the Simulation and restoring the state:
begin_stage(simulation, handle, OUTPUTS_PATH, tmp_idx, report_interval)
# Continue the existing simulation.step(...) schedule.
```

Pass the minimum allowed sigma across all stages, the full lambda bounds, and a positive reporting interval in MD steps. Initial attributes are a dictionary with charge, epsilon, sigma and lambda arrays in ghost order. Do **not** install twice if the pilot already has these hooks. The exported file and metadata are written once per setup. Keep the model available across Context rebuilds.

The zero-energy registry supplies parameter names and derivative slots because the inspected E2E implementation returns empty defaults. Existing registrations must use matching initial values. Leave both FT_GBSA_AQUEOUS_REFERENCE and FT_GBSA_PARAMETER_REGISTRY in place. When replacing LEVI, assign it a unique name at creation and use `remove_force_by_name(system, "FT_LEVI", required=True)` from integration.py before adding the next named LEVI force and rebuilding the Context. Do not remove the last force by index. Ensure the integrator includes the correction group.
