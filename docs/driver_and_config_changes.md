## What changed for Alex?

Both generations run from a config. Alex's B2AR Slurm wrapper also passed five positional arguments (replica, cfg, model path, tag, LEVI force scale). v0.6.0 **retains that driver interface** and provides ft-solv to construct it from [run] and, for submissions, [slurm]. The new scientific input is [gbsa_reference]. LEVI does not need retraining or replacement; GBSA is a second scalar force.

**Historical baseline:** alex_inputs_flextop.zip → b2ar_attr_alex/flex_top_attrdiff.py and b2ar_attr_neut.cfg. This is the neutral COMPRESS25 B2AR example actually named by sub_b2ar_set.sh, which submits sub_attr.sh. **Release endpoint:** ft-gbsa-0.6.0.zip → examples/4onm/anchor_after.py and on.cfg. The separate uploaded 4onm_flextop_setup.zip contains an intermediate flex_top_4onm.py and 4onm_cys87.cfg; it is not used as Alex's original baseline. The same-system comparison from the release uses anchor_before.py only to isolate the portable GBSA edits.

| Concern | Alex's B2AR | v0.6.0 example | What to port |
|---|---|---|---|
| Input and submission | Biological/MD config + shell exports and sbatch wrapper | [run] defines model, tag, replicas, driver, scale; [slurm] resources; frozen resolved.cfg per job | Launcher is optional for a legacy driver, useful for reproducibility |
| LEVI stages | Add and remove LEVI using stored force index; attrdiff stage rebuild hardcodes [1,1,1,1] | Names initial and rebuilt LEVI FT_LEVI; removes only that named force; uses configured weights at every stage | Name each rebuilt force and preserve a consistent weighting policy; changing weights also changes baseline dynamics |
| GBSA setup | Absent | Call add_gbsa_reference_force once after system/attribute setup, before any Context including minimization | Portable. Use current ghost indices, attributes, box, sigma bounds, lambda bounds and weights |
| Stage transition | Rebuild context, restore state/parameters | Keep GBSA installed while updating LEVI; add stage reporter after restore | Portable. Removing “last force” risks deleting GBSA or its registry |
| Validation | No independent correction to check | Opt-in ten-step test at chosen stage, separate tag, compares group-only result with analytical reference and finite differences | Portable. Set ordinary OFF control with same updated driver |
| Binding-site geometry | B2AR multi-residue centroid + ghost continuity | Unique Cys87 SG, additional SG–ghost0 tether; same idea of ghost-only continuity | System choice. Do not add a sulfur tether just to enable GBSA |
| Config values | Neutral 25 ghosts, weights 50 50 50 50, ligand_volume_nm3 1.20, final 20,000 steps | Neutral 25 ghosts, weights 1 1 1 1, volume 0.40, final 200,000 steps | Protocol/system changes; comparing B2AR against 4ONM cannot measure the effect of GBSA |

## Smallest integration change for another FT driver

1. Keep your own system preparation, pocket, LEVI and integrator. Import the integration hooks. Name the initial and subsequent LEVI objects before adding them. If you remove temporary restraints, identify them by name too.
2. Insert one attachment call before the first Context. The disabled path returns None; an enabled run installs a derivative registry (zero energy) and a separate PyTorchForceE2E. The minus sign and alpha live in the model; use plugin scale 1, not the LEVI scale.
3. At every staged context rebuild replace just FT_LEVI, restore state and all live attributes, then attach the correction reporter. Call validation after restoration and before simulation.step. Retain the existing DCD/H5 reporters.
4. Add [gbsa_reference] and optionally [run]/[slurm]. Start by comparing ON/OFF **within your own driver**, with identical baseline settings. If adopting the updated driver’s consistent attribute weights in a legacy driver, re-run the OFF control too.

The exact portable code changes are in the same-system diff below; examples/driver_hooks.py is a shorter integration sketch. Below, added lines use +, removed lines use − (ASCII minus in the patch). Context lines are unchanged. These excerpts are computed from the distributed source bytes, not reconstructed pseudocode.

## v0.6.0 driver change: detecting completion

Both 4ONM example drivers now claim a fresh output directory and count actual step increments, then publish COMPLETE.json only after the final stage. This is bookkeeping; the Hamiltonian and reporters are unchanged. anchor_before.py represents the pre-GBSA force model with the new completion guard. For the exact historical bytes use v0.5.0.

## Alex’s B2AR flex_top_attrdiff.py versus anchor_after.py

```diff
--- flex_top_attrdiff.py
+++ anchor_after.py
@@ -1,3 +1,10 @@
+# FT-GBSA: optional correction. The original five driver arguments still work.
+# 4ONM/Ubc13 Cys87 noncovalent FlexibleTopology setup.
+# Derived from Alex Dickson's flex_top_attrdiff.py supplied by the user.
+# Phase 1 only: Cys87-SG is a spatial anchor; CYS-HG1 remains present; no C-S bond/topology change.
+# Local changes: safer cfg handling, anchor validation, reproducible replicate seeds,
+# schedule-length checks, correct completion sentinel, and configured signal-force weights used at every stage.
+from ft_gbsa.completion import claim_run, mark_complete
 import os.path as osp
 import os
 import sys
@@ -7,6 +14,10 @@
 import shutil
 
 import mlforce
+
+# FT-GBSA 1: import the installed package.
+from ft_gbsa.integration import (add_gbsa_reference_force, append_gbsa_reporter,
+                                  remove_force_by_name)
 import openmm as omm
 import openmm.app as omma
 import openmm.unit as unit
@@ -31,15 +42,15 @@
 import socket
 print(f'hostname: {socket.gethostname()}')
 
-if sys.argv[1] == "-h" or sys.argv[1] == "--help" or len(sys.argv) < 1:
-    print("arguments: run_num cfg_file model_path tag")
-    exit()
-else:
-    run_num = int(sys.argv[1])
-    cfg_file = sys.argv[2]
-    model_path = sys.argv[3]
-    tag = sys.argv[4]
-    force_scale = float(sys.argv[5])
+if len(sys.argv) < 6 or sys.argv[1] in ("-h", "--help"):
+    print("arguments: run_num cfg_file model_path tag force_scale")
+    sys.exit(0 if len(sys.argv) >= 2 else 1)
+
+run_num = int(sys.argv[1])
+cfg_file = sys.argv[2]
+model_path = sys.argv[3]
+tag = sys.argv[4]
+force_scale = float(sys.argv[5])
 
 if tag in ['new_target', 'no_scale']:
     raise ValueError('hold off for now..')
@@ -104,11 +115,12 @@
 
 # set random seed
 if 'seed' in config['params']:
-    seed_num = config['params'].getint('seed')
+    seed_num = config['params'].getint('seed') + run_num
 else:
-    seed_num = np.random.randint(0, high=10000)    
-
-print("Random seed:",seed_num)
+    # Distinct but reproducible replicate seeds.
+    seed_num = 48700 + run_num
+
+print("Random seed:", seed_num)
 np.random.seed(seed_num)
 
 if not vacuum:
@@ -120,27 +132,35 @@
     psf = None
     pdb = None
 
-if not vacuum and 'rst_name' in config['inputs']:
-    
-    with open(osp.join(INPUTS_PATH,config['inputs']['rst_name']),'r') as f:
+rst_name = config['inputs'].get('rst_name', fallback='').strip()
+if not vacuum and rst_name:
+    rst_path = osp.join(INPUTS_PATH, rst_name)
+    if not osp.exists(rst_path):
+        raise FileNotFoundError(f"Configured restart does not exist: {rst_path}")
+    with open(rst_path, 'r') as f:
         state = omm.XmlSerializer.deserialize(f.read())
         rst_pos = np.array(state.getPositions().value_in_unit(unit.nanometers))
         BOX_LENGTHS = [sum(v) for v in state.getPeriodicBoxVectors().value_in_unit(unit.nanometers)]
         pdb.xyz[0] = rst_pos
 else:
-    BOX_LENGTHS = [float(bl) for bl in config['inputs'].get('box_lengths').split(' ')]
+    BOX_LENGTHS = [float(bl) for bl in config['inputs'].get('box_lengths').split()]
 
 # initialize COM to middle of the box, overwrite later if BS_SELECTION_STRING is defined
 COM = [0.5*b for b in BOX_LENGTHS]
     
 # MD simulations settings
-TEMPERATURES = [float(t) for t in config['md'].get('temperatures').split(' ')]
-USE_FINAL = [bool(int(t)) for t in config['md'].get('use_final').split(' ')]
+TEMPERATURES = [float(t) for t in config['md'].get('temperatures').split()]
+USE_FINAL = [bool(int(t)) for t in config['md'].get('use_final').split()]
 FRICTION_COEFFICIENT = config['md'].getfloat('friction_coefficient')/unit.picosecond
 TIMESTEP = config['md'].getfloat('timestep_ps')*unit.picoseconds
-NUM_STEPS = [int(n) for n in config['md'].get('num_steps').split(' ')]
-#NUM_STEPS = [int(n)*n_steps_multiplier for n in config['md'].get('num_steps').split(' ')]
-REPORT_STEPS = [int(n) for n in config['md'].get('report_steps').split(' ')]
+NUM_STEPS = [int(n) for n in config['md'].get('num_steps').split()]
+#NUM_STEPS = [int(n)*n_steps_multiplier for n in config['md'].get('num_steps').split()]
+REPORT_STEPS = [int(n) for n in config['md'].get('report_steps').split()]
+
+# All stage-wise schedules must have identical lengths.
+for _name, _arr in [('use_final', USE_FINAL), ('num_steps', NUM_STEPS), ('report_steps', REPORT_STEPS)]:
+    if len(_arr) != len(TEMPERATURES):
+        raise ValueError(f"{_name} has {len(_arr)} entries but temperatures has {len(TEMPERATURES)}")
 
 
 n_ghosts = config['params'].getint('n_ghosts')
@@ -153,7 +173,7 @@
           'epsilon' : config['params'].getfloat('fric_coeff_epsilon'),
           'lambda' : config['params'].getfloat('fric_coeff_lambda')}
 
-sf_weights = [float(t) for t in config['params'].get('signal_force_weights').split(' ')]
+sf_weights = [float(t) for t in config['params'].get('signal_force_weights').split()]
 
 # system building values
 WIDTH = config['init'].getfloat('width_nm')
@@ -164,8 +184,12 @@
 # force group values
 #MAX_FORCE_SCALE = config['forces'].getfloat('max_force_scale')
 MAX_FORCE_SCALE = force_scale
-MLFORCE_SCALE = [float(t) for t in config['forces'].get('mlforce_scale').split(' ')]
-NB_FORCE_SCALE = [float(t) for t in config['forces'].get('nbforce_scale').split(' ')]
+MLFORCE_SCALE = [float(t) for t in config['forces'].get('mlforce_scale').split()]
+NB_FORCE_SCALE = [float(t) for t in config['forces'].get('nbforce_scale').split()]
+if len(MLFORCE_SCALE) != len(TEMPERATURES) or len(NB_FORCE_SCALE) != len(TEMPERATURES):
+    raise ValueError(
+        f"mlforce_scale ({len(MLFORCE_SCALE)}) and nbforce_scale ({len(NB_FORCE_SCALE)}) "
+        f"must match temperatures ({len(TEMPERATURES)})")
 if 'use_global' in config['forces']:
     use_global = [float(t) for t in config['forces'].get('use_global').split(' ')]
 else:
@@ -184,12 +208,12 @@
 cont_force_k = config['forces'].getfloat('cont_force_k')
 
 # minimization values
-first_step_prot_restr = bool(config['md'].getint('first_step_prot_restr'))
+first_step_prot_restr = config['md'].getboolean('first_step_prot_restr', fallback=False)
 MIN_TOL = config['md'].getfloat('mini_tol')
 MIN_MAXITR = config['md'].getint('mini_max_iter')
 
 # barostat values
-PRESSURE = config['forces'].getfloat('pressure_bar') #* unit.bar
+PRESSURE = config['forces'].getfloat('pressure_bar', fallback=1.01325) # bar; inactive when barostat_type=none
 BAROSTAT_TYPE = config['forces'].get('barostat_type').lower()
 
 TMP_BOUNDS = {'charge': ([float(t) for t in config['params'].get('charge_lower_bound').split(' ')],
@@ -218,15 +242,16 @@
 if not osp.exists(OUTPUTS_PATH):
     os.makedirs(OUTPUTS_PATH)
 
-if osp.exists(osp.join(OUTPUTS_PATH,'heating7.dcd')):
-    print('job already exists, exiting')
-    sys.exit()
-    
+if not claim_run(OUTPUTS_PATH, NUM_STEPS):
+    print("Verified completed production run:", OUTPUTS_PATH)
+    sys.exit(0)
+observed_steps = []
+
 with open(osp.join(OUTPUTS_PATH,'args.txt'),'w') as f:
     print(sys.argv,file=f)
 
 for fname in cfg_files:
-    shutil.copy2(fname, osp.join(OUTPUTS_PATH,fname))
+    shutil.copy2(fname, osp.join(OUTPUTS_PATH,osp.basename(fname)))
 
 if __name__ == '__main__':
 
@@ -265,8 +290,16 @@
         print(f"Removing {n_waters} waters from the psf..")
 
         if len(BS_SELECTION_STRING) > 0:
-            ## get centroid of binding site residues
+            ## get centroid of binding site residues / atoms
             bs_idxs = pdb.top.select(BS_SELECTION_STRING)
+            if len(bs_idxs) != 1:
+                raise ValueError(
+                    f"For this 4ONM setup the anchor selection must resolve to exactly one Cys87 SG atom; "
+                    f"selection '{BS_SELECTION_STRING}' returned {len(bs_idxs)} atoms: {bs_idxs.tolist()}")
+            anchor_atom = pdb.top.atom(int(bs_idxs[0]))
+            if anchor_atom.name != 'SG' or anchor_atom.residue.name != 'CYS' or anchor_atom.residue.resSeq != 87:
+                raise ValueError(f"Unexpected anchor atom: {anchor_atom}")
+            print(f"Anchor before water deletion: index={int(bs_idxs[0])} atom={anchor_atom} resSeq={anchor_atom.residue.resSeq}")
             COM = pdb.xyz[0,bs_idxs].mean(axis=0)
     
         # find water atoms to delete
@@ -281,6 +314,11 @@
         # rebuild bs_idxs in case the indices changed after deletion
         if len(BS_SELECTION_STRING) > 0:
             bs_idxs = new_pdb.topology.select(BS_SELECTION_STRING)
+            if len(bs_idxs) != 1:
+                raise ValueError(f"Anchor changed unexpectedly after water deletion: {bs_idxs.tolist()}")
+            anchor_atom = new_pdb.topology.atom(int(bs_idxs[0]))
+            print(f"Anchor after water deletion: index={int(bs_idxs[0])} atom={anchor_atom} resSeq={anchor_atom.residue.resSeq}")
+            print("NOTE: Cys is left protonated; no C-S bond or protein topology modification is introduced.")
             
         prot_idxs = new_pdb.top.select('protein')
         bb_idxs = new_pdb.top.select('protein and backbone')
@@ -358,6 +396,8 @@
             raise ValueError("Unknown mlforce type!")
 
 
+        # FT-GBSA 2: identify LEVI separately from the correction.
+        e2e_mlforce.setName("FT_LEVI")
         e2e_mlforce.setForceGroup(mlforce_group)
         e2e_mlforce_idx = system.addForce(e2e_mlforce)
 
@@ -416,10 +456,54 @@
     else:
         raise ValueError(f'Invalid ghost-ghost nonbonded type: {gg_nb_type}')
 
+
+    # Continuity forces
     if cont_force_k > 0:
-        con_force = ContForce()
-        con_force.addBond(ghost_particle_idxs, len(ghost_particle_idxs), cont_force_dist, cont_force_k)
-        system.addForce(con_force)
+
+        # Samik comments: This part should be exactly same as the non-covalent ghost    
+        # 1. Ordinary ghost-ghost connectivity similar to what we 
+        ghost_cont_force = ContForce()
+        ghost_cont_force.addBond(
+            ghost_particle_idxs,
+            len(ghost_particle_idxs),
+            cont_force_dist,
+            cont_force_k
+        )
+        system.addForce(ghost_cont_force)
+
+        # 2. pseudo-covalent connection: Cys87-SG with ghost 0
+        if len(bs_idxs) != 1:
+            raise ValueError(
+                f"Expected exactly one Cys-SG anchor, "
+                f"but got {len(bs_idxs)} atoms: {bs_idxs}"
+            )
+
+        sg_idx = int(bs_idxs[0])
+
+        # First ghost in the FlexibleTopology molecule
+        anchor_ghost_local_idx = 0
+        anchor_ghost_idx = ghost_particle_idxs[anchor_ghost_local_idx]
+
+        anchor_cont_force = ContForce()
+        anchor_cont_force.addBond(
+            [sg_idx, anchor_ghost_idx],
+            2,
+            cont_force_dist,
+            cont_force_k
+        )
+        system.addForce(anchor_cont_force)
+
+        print(
+            f"Ghost continuity: {len(ghost_particle_idxs)} ghosts, "
+            f"d={cont_force_dist} nm, k={cont_force_k}"
+        )
+        print(
+            f"Pseudo-covalent anchor: "
+            f"SG system index={sg_idx} <--> "
+            f"ghost local index={anchor_ghost_local_idx}, "
+            f"system index={anchor_ghost_idx}; "
+            f"d={cont_force_dist} nm, k={cont_force_k}"
+        )
 
     if BAROSTAT_TYPE != 'none':
         if BAROSTAT_TYPE == 'membrane':
@@ -435,6 +519,20 @@
                                 n_ghosts=n_ghosts,
                                 group_num=ghostghost_nb_group,
                                 initial_attr=init_attr)
+
+    # FT-GBSA 3: attach once, before the first OpenMM Context.
+    # A separate scalar term, independent of LEVI/nbforce heating schedules.
+    # The force survives every stage's Simulation/Context rebuild.
+    gbsa_reference = add_gbsa_reference_force(
+        system=system, ghost_indices=ghost_particle_idxs, initial_attr=init_attr,
+        config=config, output_dir=OUTPUTS_PATH, barostat_type=BAROSTAT_TYPE,
+        lambda_bounds=TMP_BOUNDS['lambda'], signal_force_weights=sf_weights,
+        sigma_min_nm=min(TMP_BOUNDS['sigma'][0]))
+
+    if os.environ.get("FT_GBSA_VALIDATE", "0") == "1":
+        validation_stage = int(os.environ.get("FT_GBSA_VALIDATE_STAGE", "0"))
+        if gbsa_reference is None or not 0 <= validation_stage < len(TEMPERATURES):
+            raise ValueError("Validation requires enabled GBSA and a valid stage index")
 
     platform = omm.Platform.getPlatformByName('CUDA')
     prop = dict(CudaPrecision='single')
@@ -496,6 +594,7 @@
 
                 positions = simulation.context.getState(getPositions=True,enforcePeriodicBox=True).getPositions()
                 prot_restr_force = build_protein_restraint_force(positions,prot_idxs,bb_idxs,box_sizes)
+                prot_restr_force.setName("FT_initial_protein_restraint")
                 prot_restr_force_idx = system.addForce(prot_restr_force)
         elif tmp_idx == 1:  # add barostat
             if BAROSTAT_TYPE != 'none':
@@ -505,10 +604,10 @@
             if BAROSTAT_TYPE != 'none':
                 system.getForce(barostat_idx).setDefaultTemperature(temp)
 
-        if e2e_mlforce_idx is not None:
+        # FT-GBSA 4: replace only LEVI during schedule changes.
+        if remove_force_by_name(system, "FT_LEVI"):
             print("Removing old mlforce..")
-            # re-add e2e_mlforce with updated switching parameter
-            system.removeForce(e2e_mlforce_idx)
+            # Find by name: earlier removals can shift stored force indices.
 
         e2e_mlforce_idx = None
         if MAX_FORCE_SCALE*MLFORCE_SCALE[tmp_idx] != 0:
@@ -539,7 +638,7 @@
             elif mlforce_type == "attrdiff":
                 e2e_mlforce = mlforce.PyTorchForceE2E(file=mlforce_model_path,
                                                       particleIndices=mlforce.vectori(ghost_particle_idxs),
-                                                      signalForceWeights=mlforce.vectord([1,1,1,1]),
+                                                      signalForceWeights=mlforce.vectord([sf_weights[0],sf_weights[1],sf_weights[2],sf_weights[3]]),
                                                       scale=MAX_FORCE_SCALE*MLFORCE_SCALE[tmp_idx],
                                                       offset=0.0,
                                                       useLambda=False,
@@ -550,6 +649,7 @@
                 raise ValueError("Unknown mlforce type!")
 
             print("Adding new mlforce to system..")
+            e2e_mlforce.setName("FT_LEVI")
             e2e_mlforce.setForceGroup(mlforce_group)
             e2e_mlforce_idx = system.addForce(e2e_mlforce)
         else:
@@ -589,12 +689,27 @@
                                                            potentialEnergy=True,
                                                            temperature=True))
     
+        # FT-GBSA 5: report the correction and optionally validate this stage.
+        append_gbsa_reporter(
+            simulation, gbsa_reference,
+            osp.join(OUTPUTS_PATH, f'gbsa_reference{tmp_idx}.csv'),
+            REPORT_STEPS[tmp_idx])
+
+        # Opt-in numerical check: ten real MD steps at the selected stage, then exit.
+        if os.environ.get("FT_GBSA_VALIDATE", "0") == "1":
+            from ft_gbsa.validation import run_validation_if_requested
+            run_validation_if_requested(simulation, gbsa_reference, OUTPUTS_PATH, tmp_idx)
+
         print("Running dynamics..")
+        start_step = simulation.currentStep
         simulation.step(NUM_STEPS[tmp_idx])
+        observed_steps.append(simulation.currentStep - start_step)
 
         print("Saving state..")
         latest_state = simulation.context.getState(getPositions=True,enforcePeriodicBox=True)
         latest_par = getParameters(simulation, n_ghosts, get_assignment=False)
 
         if tmp_idx == 0 and first_step_prot_restr:
-            system.removeForce(prot_restr_force_idx)            
+            remove_force_by_name(system, "FT_initial_protein_restraint", required=True)
+
+    mark_complete(OUTPUTS_PATH, NUM_STEPS, observed_steps)
```

## Alex’s B2AR b2ar_attr_neut.cfg versus on.cfg

```diff
--- b2ar_attr_neut.cfg
+++ on.cfg
@@ -1,51 +1,69 @@
 [params]
+# COMPRESS25 / LEVI setup used in Alex's recent B2AR attrdiff runs.
 n_ghosts = 25
-ghost_mass = 20 
+ghost_mass = 20
 gg_epsilon = 0.5
 elec_scale = 1.5
 platform = CUDA
 vacuum = False
+
+# Distinct replicate seeds are generated as seed + run_num.
+seed = 48700
+
+# Keep the generated object neutral for the first 4ONM test.
+net_charge = 0.0
 max_charge_variance = 0.08 0.16
-net_charge = 0.0
-                    # initial final
-sigma_lower_bound = 0.2 0.05
-sigma_upper_bound = 0.4 0.4
-charge_lower_bound = -0.5 -1.0
-charge_upper_bound = 0.5 2.0
-epsilon_lower_bound = 0.03 0.03
-epsilon_upper_bound = 1.50 1.50
-lambda_lower_bound = 1.0 1.0
-lambda_upper_bound = 1.0 1.0
 
-fric_coeff_sigma = 100000
-fric_coeff_lambda = 100000
-fric_coeff_charge = 100000
+# initial-stage and final-stage continuous-attribute bounds
+#                       initial   final
+sigma_lower_bound   =  0.20 0.05
+sigma_upper_bound   =  0.40 0.40
+charge_lower_bound  = -0.50 -1.00
+charge_upper_bound  =  0.50 2.00
+epsilon_lower_bound =  0.03 0.03
+epsilon_upper_bound =  1.50 1.50
+lambda_lower_bound  =  1.00 1.00
+lambda_upper_bound  =  1.00 1.00
+
+fric_coeff_sigma   = 100000
+fric_coeff_lambda  = 100000
+fric_coeff_charge  = 100000
 fric_coeff_epsilon = 100000
 
-signal_force_weights = 50. 50. 50. 50.
+# Used consistently at all stages by flex_top_4onm.py.
+signal_force_weights = 1.0 1.0 1.0 1.0 
 
 [paths]
-output_base_folder = /dickson/s1/alexrd/flex_top/b2ar_attr
-inputs_path = ./inputs/
-#mlforce_model_path = /home/alexrd/mlforce_ft/tests/test_script_e2e_attr_diff.pt
+output_base_folder = ./outputs
+inputs_path = /dickson/s1/bosesami/flextop_trial/4onm/charmm-gui-8996894292/openmm/
 mlforce_type = attrdiff
 
 [inputs]
-psf_name = step5_input.psf
-pdb_name = step5_input.pdb
-rst_name = step6.6_equilibration.rst
+# Topology/coordinates come from the final solvated CHARMM-GUI build.
+# The FlexibleTopology run starts from the equilibrated CHARMM-GUI restart.
+psf_name = step3_input.psf
+pdb_name = step3_input.pdb
+rst_name = step4_equilibration.rst
 toppar_str_name = toppar.str
+box_lengths = 7.9 7.9 7.9
 
 [binding_site]
-selection_string = chainid 0 and residue 1109 1110 1113 1117 1191 1192 1193 1200 1203 1207 1289 1290 1293 1309 1312 1316
-ligand_volume_nm3 = 1.20
+# Robust identity-based selection. In the supplied CHARMM-GUI build this is
+# zero-based atom index 1377 (PDB/PSF serial 1378), topology residue index 85.
+selection_string = protein and resSeq 87 and name SG
+
+# 0.40 nm^3 removes int(0.40/0.0299) = 13 nearest waters around Cys87-SG.
+# Start here; this is a parameter to tune later.
+ligand_volume_nm3 = 0.40
 
 [forces]
-max_force_scale = 1.0
-mlforce_scale = 0.1 0.2 0.5 0.8 1.0 1.0
-nbforce_scale = 0.2 0.2 0.2 0.2 0.2 0.2
+# The run force_scale multiplies this schedule. Start with force_scale=1.
+mlforce_scale = 0.10 0.20 0.50 0.80 1.00 1.00
+nbforce_scale = 0.20 0.20 0.20 0.20 0.20 0.20
+
 diff_sigma = 0.04
 
+# Alex's recent neutral COMPRESS25 B2AR setup.
 gg_nb_type = nb12
 ghost_ghost_com_group = 27
 ghost_ghost_nb_group = 28
@@ -53,26 +71,56 @@
 mlforce_group = 30
 pe_report_group = 30
 
-barostat_membrane_surface_tension = 200
 use_attr_force = yes
 
+# Ghost connectivity and the separate SG–ghost0 anchor use these settings.
 cont_force_dist_nm = 0.25
 cont_force_k = 10000
 
+# Keep the first transfer test NVT, as in Alex's B2AR attr_neut setup.
 barostat_type = none
 
 [md]
+# Optional first-stage restraint (disabled here).
+first_step_prot_restr = no
+
 temperatures = 10 10 100 200 300 300
-use_final = 0 0 0 0 0 1
+use_final = 0 0 0 0 0 0
 friction_coefficient = 10.0
 timestep_ps = 0.002
-num_steps = 1000 1000 1000 1000 20000 20000
+num_steps = 1000 1000 1000 1000 20000 200000
 report_steps = 100 100 100 100 1000 1000
 mini_tol = 100
 mini_max_iter = 1000
 
 [init]
-width_nm = 0.9
-min_dist_nm = 0.2
+width_nm = 0.90
+min_dist_nm = 0.20
 gg_min_dist_nm = 0.15
-init_charge_bounds = -0.1 0.1
+init_charge_bounds = -0.10 0.10
+
+[run]
+driver = anchor_after.py
+model_path = /home/alexrd/levi/assets/compress/compress_norm_111k.pt
+tag = carbon_on
+force_scale = 1.0
+replicas = 5
+validation_stage = 0
+libtorch_root = /home/alexrd/libtorch2.4
+extension_lib = /home/alexrd/locallib/lib64
+
+[slurm]
+partition = dickson
+gres = gpu:1
+cpus_per_gpu = 8
+walltime = 23:59:00
+
+[gbsa_reference]
+enabled = yes
+alpha = 1.0
+radius_mode = fixed
+fixed_radius_nm = 0.170
+screening_scale = 0.72
+full_engulfment = yes
+backend = libtorch
+libtorch_executable = ../../build-libtorch/ft_gbsa_libtorch
```

## Same-system GBSA edits

```diff
--- anchor_before.py
+++ anchor_after.py
@@ -1,3 +1,4 @@
+# FT-GBSA: optional correction. The original five driver arguments still work.
 # 4ONM/Ubc13 Cys87 noncovalent FlexibleTopology setup.
 # Derived from Alex Dickson's flex_top_attrdiff.py supplied by the user.
 # Phase 1 only: Cys87-SG is a spatial anchor; CYS-HG1 remains present; no C-S bond/topology change.
@@ -13,6 +14,10 @@
 import shutil
 
 import mlforce
+
+# FT-GBSA 1: import the installed package.
+from ft_gbsa.integration import (add_gbsa_reference_force, append_gbsa_reporter,
+                                  remove_force_by_name)
 import openmm as omm
 import openmm.app as omma
 import openmm.unit as unit
@@ -246,7 +251,7 @@
     print(sys.argv,file=f)
 
 for fname in cfg_files:
-    shutil.copy2(fname, osp.join(OUTPUTS_PATH,fname))
+    shutil.copy2(fname, osp.join(OUTPUTS_PATH,osp.basename(fname)))
 
 if __name__ == '__main__':
 
@@ -391,6 +396,8 @@
             raise ValueError("Unknown mlforce type!")
 
 
+        # FT-GBSA 2: identify LEVI separately from the correction.
+        e2e_mlforce.setName("FT_LEVI")
         e2e_mlforce.setForceGroup(mlforce_group)
         e2e_mlforce_idx = system.addForce(e2e_mlforce)
 
@@ -513,6 +520,20 @@
                                 group_num=ghostghost_nb_group,
                                 initial_attr=init_attr)
 
+    # FT-GBSA 3: attach once, before the first OpenMM Context.
+    # A separate scalar term, independent of LEVI/nbforce heating schedules.
+    # The force survives every stage's Simulation/Context rebuild.
+    gbsa_reference = add_gbsa_reference_force(
+        system=system, ghost_indices=ghost_particle_idxs, initial_attr=init_attr,
+        config=config, output_dir=OUTPUTS_PATH, barostat_type=BAROSTAT_TYPE,
+        lambda_bounds=TMP_BOUNDS['lambda'], signal_force_weights=sf_weights,
+        sigma_min_nm=min(TMP_BOUNDS['sigma'][0]))
+
+    if os.environ.get("FT_GBSA_VALIDATE", "0") == "1":
+        validation_stage = int(os.environ.get("FT_GBSA_VALIDATE_STAGE", "0"))
+        if gbsa_reference is None or not 0 <= validation_stage < len(TEMPERATURES):
+            raise ValueError("Validation requires enabled GBSA and a valid stage index")
+
     platform = omm.Platform.getPlatformByName('CUDA')
     prop = dict(CudaPrecision='single')
 
@@ -573,6 +594,7 @@
 
                 positions = simulation.context.getState(getPositions=True,enforcePeriodicBox=True).getPositions()
                 prot_restr_force = build_protein_restraint_force(positions,prot_idxs,bb_idxs,box_sizes)
+                prot_restr_force.setName("FT_initial_protein_restraint")
                 prot_restr_force_idx = system.addForce(prot_restr_force)
         elif tmp_idx == 1:  # add barostat
             if BAROSTAT_TYPE != 'none':
@@ -582,10 +604,10 @@
             if BAROSTAT_TYPE != 'none':
                 system.getForce(barostat_idx).setDefaultTemperature(temp)
 
-        if e2e_mlforce_idx is not None:
+        # FT-GBSA 4: replace only LEVI during schedule changes.
+        if remove_force_by_name(system, "FT_LEVI"):
             print("Removing old mlforce..")
-            # re-add e2e_mlforce with updated switching parameter
-            system.removeForce(e2e_mlforce_idx)
+            # Find by name: earlier removals can shift stored force indices.
 
         e2e_mlforce_idx = None
         if MAX_FORCE_SCALE*MLFORCE_SCALE[tmp_idx] != 0:
@@ -627,6 +649,7 @@
                 raise ValueError("Unknown mlforce type!")
 
             print("Adding new mlforce to system..")
+            e2e_mlforce.setName("FT_LEVI")
             e2e_mlforce.setForceGroup(mlforce_group)
             e2e_mlforce_idx = system.addForce(e2e_mlforce)
         else:
@@ -666,6 +689,17 @@
                                                            potentialEnergy=True,
                                                            temperature=True))
     
+        # FT-GBSA 5: report the correction and optionally validate this stage.
+        append_gbsa_reporter(
+            simulation, gbsa_reference,
+            osp.join(OUTPUTS_PATH, f'gbsa_reference{tmp_idx}.csv'),
+            REPORT_STEPS[tmp_idx])
+
+        # Opt-in numerical check: ten real MD steps at the selected stage, then exit.
+        if os.environ.get("FT_GBSA_VALIDATE", "0") == "1":
+            from ft_gbsa.validation import run_validation_if_requested
+            run_validation_if_requested(simulation, gbsa_reference, OUTPUTS_PATH, tmp_idx)
+
         print("Running dynamics..")
         start_step = simulation.currentStep
         simulation.step(NUM_STEPS[tmp_idx])
@@ -676,6 +710,6 @@
         latest_par = getParameters(simulation, n_ghosts, get_assignment=False)
 
         if tmp_idx == 0 and first_step_prot_restr:
-            system.removeForce(prot_restr_force_idx)
+            remove_force_by_name(system, "FT_initial_protein_restraint", required=True)
 
     mark_complete(OUTPUTS_PATH, NUM_STEPS, observed_steps)
```

## Matched ON versus OFF settings

```diff
--- off.cfg
+++ on.cfg
@@ -102,7 +102,7 @@
 [run]
 driver = anchor_after.py
 model_path = /home/alexrd/levi/assets/compress/compress_norm_111k.pt
-tag = carbon_off
+tag = carbon_on
 force_scale = 1.0
 replicas = 5
 validation_stage = 0
@@ -116,7 +116,7 @@
 walltime = 23:59:00
 
 [gbsa_reference]
-enabled = no
+enabled = yes
 alpha = 1.0
 radius_mode = fixed
 fixed_radius_nm = 0.170
```
