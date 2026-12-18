# FT-GBSA: optional correction. The original five driver arguments still work.
# 4ONM/Ubc13 Cys87 noncovalent FlexibleTopology setup.
# Derived from Alex Dickson's flex_top_attrdiff.py supplied by the user.
# Phase 1 only: Cys87-SG is a spatial anchor; CYS-HG1 remains present; no C-S bond/topology change.
# Local changes: safer cfg handling, anchor validation, reproducible replicate seeds,
# schedule-length checks, correct completion sentinel, and configured signal-force weights used at every stage.
from ft_gbsa.completion import claim_run, mark_complete
import os.path as osp
import os
import sys
import configparser
import glob
import pickle as pkl
import shutil

import mlforce

# FT-GBSA 1: import the installed package.
from ft_gbsa.integration import (add_gbsa_reference_force, append_gbsa_reporter,
                                  remove_force_by_name)
import openmm as omm
import openmm.app as omma
import openmm.unit as unit

import numpy as np

from flexibletopology.system_prep import removeFromPSF, removeFromPDB, findCloseWaterAtoms
from flexibletopology.forces.static import build_protein_restraint_force
from flexibletopology.forces.static import add_ghosts_to_nb_forces, add_custom_cbf_com, add_custom_cbf, add_static_gg_excl_nbforce
from flexibletopology.forces.dynamic import add_gs_forces, add_gg_nb_force, add_gg_nb12_force, add_gg_nb12_nocharge_force
from flexibletopology.forces.attributes import add_attr_force
from flexibletopology.utils.reporters import H5Reporter
from flexibletopology.utils.initialize import gen_init_attr, gen_init_pos
from flexibletopology.utils.integrators import CustomHybridIntegratorRestrictedChargeVariance
from flexibletopology.utils.openmmutils import read_params, getParameters, setParameters, nb_params_from_charmm_psf, add_ghosts_to_system, get_platform
from flexibletopology.attr_minimizer import AttrMinimizer


from contforceplugin import ContForce

# get the GPU number
import socket
print(f'hostname: {socket.gethostname()}')

if len(sys.argv) < 6 or sys.argv[1] in ("-h", "--help"):
    print("arguments: run_num cfg_file model_path tag force_scale")
    sys.exit(0 if len(sys.argv) >= 2 else 1)

run_num = int(sys.argv[1])
cfg_file = sys.argv[2]
model_path = sys.argv[3]
tag = sys.argv[4]
force_scale = float(sys.argv[5])

if tag in ['new_target', 'no_scale']:
    raise ValueError('hold off for now..')
    
config = configparser.ConfigParser()

cfg_files = [cfg_file]

for fname in cfg_files:
    config.read(fname)
    print(f"Reading {fname}..")

# set input paths
PLATFORM = config['params'].get('PLATFORM')
INPUTS_PATH = config['paths'].get('inputs_path')
BASE_FOLDER = config['paths'].get('output_base_folder')
#mlforce_model_path = config['paths'].get('mlforce_model_path')
mlforce_model_path = model_path
mlforce_type = config['paths'].get('mlforce_type')

vacuum = config.getboolean('params', 'vacuum')

#### System specific information
if INPUTS_PATH is not None:
    if not vacuum:
        SYSTEM_PSF = osp.join(INPUTS_PATH, config['inputs'].get('psf_name')) # name of psf file 
        ORIG_PDB = osp.join(INPUTS_PATH, config['inputs'].get('pdb_name'))  # name of pdb file -- input
        TOPPAR_STR = config['inputs'].get('toppar_str_name')
    else:
        SYSTEM_PSF = None
        ORIG_PDB = None
        TOPPAR_STR = None
else:
    SYSTEM_PSF = None
    ORIG_PDB = None
    TOPPAR_STR = None

if SYSTEM_PSF is None:
    print("No PSF given, performing vacuum simulation...")
    vacuum = True
elif not osp.exists(SYSTEM_PSF):
    raise ValueError(f"Error! PSF file {SYSTEM_PSF} does not exist")

# initialize binding site idxs to empty list, overwrite later if BS_SELECTION_STRING is present
bs_idxs = []

if not vacuum:
    
    if 'selection_string' in config['binding_site']:
        BS_SELECTION_STRING = config['binding_site'].get('selection_string')  # mdtraj selection string used to determine binding site centroid
    else:
        BS_SELECTION_STRING = ""
    if 'ligand_volume_nm3' in config['binding_site']:
        LIG_VOL = config['binding_site'].getfloat('ligand_volume_nm3') 
    else:
        LIG_VOL = 0
    
    if 'system_cont_force_idxs' in config['binding_site']:
        SYSTEM_CONT_FORCE_IDXS = [int(a) for a in config['binding_site'].get('system_cont_force_idxs').split(' ')]
    else:
        SYSTEM_CONT_FORCE_IDXS = []

# set random seed
if 'seed' in config['params']:
    seed_num = config['params'].getint('seed') + run_num
else:
    # Distinct but reproducible replicate seeds.
    seed_num = 48700 + run_num

print("Random seed:", seed_num)
np.random.seed(seed_num)

if not vacuum:
    # load files
    import mdtraj as mdj
    psf = omma.CharmmPsfFile(SYSTEM_PSF)
    pdb = mdj.load_pdb(ORIG_PDB)
else:
    psf = None
    pdb = None

rst_name = config['inputs'].get('rst_name', fallback='').strip()
if not vacuum and rst_name:
    rst_path = osp.join(INPUTS_PATH, rst_name)
    if not osp.exists(rst_path):
        raise FileNotFoundError(f"Configured restart does not exist: {rst_path}")
    with open(rst_path, 'r') as f:
        state = omm.XmlSerializer.deserialize(f.read())
        rst_pos = np.array(state.getPositions().value_in_unit(unit.nanometers))
        BOX_LENGTHS = [sum(v) for v in state.getPeriodicBoxVectors().value_in_unit(unit.nanometers)]
        pdb.xyz[0] = rst_pos
else:
    BOX_LENGTHS = [float(bl) for bl in config['inputs'].get('box_lengths').split()]

# initialize COM to middle of the box, overwrite later if BS_SELECTION_STRING is defined
COM = [0.5*b for b in BOX_LENGTHS]
    
# MD simulations settings
TEMPERATURES = [float(t) for t in config['md'].get('temperatures').split()]
USE_FINAL = [bool(int(t)) for t in config['md'].get('use_final').split()]
FRICTION_COEFFICIENT = config['md'].getfloat('friction_coefficient')/unit.picosecond
TIMESTEP = config['md'].getfloat('timestep_ps')*unit.picoseconds
NUM_STEPS = [int(n) for n in config['md'].get('num_steps').split()]
#NUM_STEPS = [int(n)*n_steps_multiplier for n in config['md'].get('num_steps').split()]
REPORT_STEPS = [int(n) for n in config['md'].get('report_steps').split()]

# All stage-wise schedules must have identical lengths.
for _name, _arr in [('use_final', USE_FINAL), ('num_steps', NUM_STEPS), ('report_steps', REPORT_STEPS)]:
    if len(_arr) != len(TEMPERATURES):
        raise ValueError(f"{_name} has {len(_arr)} entries but temperatures has {len(TEMPERATURES)}")


n_ghosts = config['params'].getint('n_ghosts')
GHOST_MASS = config['params'].getfloat('ghost_mass')
gg_escale = config['params'].getfloat('elec_scale')
gg_epsilon = config['params'].getfloat('gg_epsilon')

coeffs = {'sigma' : config['params'].getfloat('fric_coeff_sigma'),
          'charge' : config['params'].getfloat('fric_coeff_charge'),
          'epsilon' : config['params'].getfloat('fric_coeff_epsilon'),
          'lambda' : config['params'].getfloat('fric_coeff_lambda')}

sf_weights = [float(t) for t in config['params'].get('signal_force_weights').split()]

# system building values
WIDTH = config['init'].getfloat('width_nm')
MIN_DIST = config['init'].getfloat('min_dist_nm')
GG_MIN_DIST = config['init'].getfloat('gg_min_dist_nm')
INIT_CHARGE_BOUNDS = [float(t) for t in config['init'].get('init_charge_bounds').split(' ')]

# force group values
#MAX_FORCE_SCALE = config['forces'].getfloat('max_force_scale')
MAX_FORCE_SCALE = force_scale
MLFORCE_SCALE = [float(t) for t in config['forces'].get('mlforce_scale').split()]
NB_FORCE_SCALE = [float(t) for t in config['forces'].get('nbforce_scale').split()]
if len(MLFORCE_SCALE) != len(TEMPERATURES) or len(NB_FORCE_SCALE) != len(TEMPERATURES):
    raise ValueError(
        f"mlforce_scale ({len(MLFORCE_SCALE)}) and nbforce_scale ({len(NB_FORCE_SCALE)}) "
        f"must match temperatures ({len(TEMPERATURES)})")
if 'use_global' in config['forces']:
    use_global = [float(t) for t in config['forces'].get('use_global').split(' ')]
else:
    use_global = None
diff_sigma = config['forces'].getfloat('diff_sigma')
mlforce_group = config['forces'].getint('mlforce_group')
ghostghost_nb_group = config['forces'].getint('ghost_ghost_nb_group')
systemghost_group = config['forces'].getint('system_ghost_nb_group')
pe_report_group = config['forces'].getint('pe_report_group')
gg_com_group = config['forces'].getint('ghost_ghost_com_group')
gg_nb_type = config['forces'].get('gg_nb_type')
USE_ATTR_FORCE = config['forces'].getboolean('use_attr_force')

# cont force things
cont_force_dist = config['forces'].getfloat('cont_force_dist_nm')
cont_force_k = config['forces'].getfloat('cont_force_k')

# minimization values
first_step_prot_restr = config['md'].getboolean('first_step_prot_restr', fallback=False)
MIN_TOL = config['md'].getfloat('mini_tol')
MIN_MAXITR = config['md'].getint('mini_max_iter')

# barostat values
PRESSURE = config['forces'].getfloat('pressure_bar', fallback=1.01325) # bar; inactive when barostat_type=none
BAROSTAT_TYPE = config['forces'].get('barostat_type').lower()

TMP_BOUNDS = {'charge': ([float(t) for t in config['params'].get('charge_lower_bound').split(' ')],
                         [float(t) for t in config['params'].get('charge_upper_bound').split(' ')]),
              'sigma': ([float(t) for t in config['params'].get('sigma_lower_bound').split(' ')],
                         [float(t) for t in config['params'].get('sigma_upper_bound').split(' ')]),
              'epsilon': ([float(t) for t in config['params'].get('epsilon_lower_bound').split(' ')],
                         [float(t) for t in config['params'].get('epsilon_upper_bound').split(' ')]),
              'lambda': ([float(t) for t in config['params'].get('lambda_lower_bound').split(' ')],
                         [float(t) for t in config['params'].get('lambda_upper_bound').split(' ')])}

BOUNDS = {}
FINAL_BOUNDS = {}
for b in TMP_BOUNDS.keys():
    BOUNDS[b] = (TMP_BOUNDS[b][0][0],TMP_BOUNDS[b][1][0])
    FINAL_BOUNDS[b] = (TMP_BOUNDS[b][0][1],TMP_BOUNDS[b][1][1])
    
MAX_CHARGE_VARIANCE = [float(t) for t in config['params'].get('max_charge_variance').split(' ')]
NET_CHARGE = config['params'].getfloat('net_charge')

# Set up platform information
platform, prop = get_platform(PLATFORM)

OUTPUTS_PATH = osp.join(BASE_FOLDER,f'{tag}',f'run{run_num}')

if not osp.exists(OUTPUTS_PATH):
    os.makedirs(OUTPUTS_PATH)

if not claim_run(OUTPUTS_PATH, NUM_STEPS):
    print("Verified completed production run:", OUTPUTS_PATH)
    sys.exit(0)
observed_steps = []

with open(osp.join(OUTPUTS_PATH,'args.txt'),'w') as f:
    print(sys.argv,file=f)

for fname in cfg_files:
    shutil.copy2(fname, osp.join(OUTPUTS_PATH,osp.basename(fname)))

if __name__ == '__main__':

    #omm.Platform.loadPluginsFromDirectory(plugins_path)

    init_bounds = BOUNDS.copy()
    init_bounds['sigma'] = (init_bounds['sigma'][0],MIN_DIST)
    if len(INIT_CHARGE_BOUNDS) == 2:
        init_bounds['charge'] = INIT_CHARGE_BOUNDS

    init_attr = gen_init_attr(n_ghosts, init_bounds, total_charge=NET_CHARGE, init_lambda=1.0)

    if vacuum:
        ghost_particle_idxs = list(range(n_ghosts))
        
        # make an empty topology
        topology = omma.Topology()

        # make an empty system
        system = omm.System()
        system.setDefaultPeriodicBoxVectors([BOX_LENGTHS[0],0,0],
                                            [0,BOX_LENGTHS[1],0],
                                            [0,0,BOX_LENGTHS[2]])

        system, new_top = add_ghosts_to_system(system, topology, n_ghosts, GHOST_MASS)

        n_system = 0
        exclusion_list = []
    else:
        # water volume (calculated from STP density of water)
        water_vol = 0.0299 # nm^3/molecule

        # find out how many waters to remove
        n_waters = int(LIG_VOL/water_vol)

        print(f"Removing {n_waters} waters from the psf..")

        if len(BS_SELECTION_STRING) > 0:
            ## get centroid of binding site residues / atoms
            bs_idxs = pdb.top.select(BS_SELECTION_STRING)
            if len(bs_idxs) != 1:
                raise ValueError(
                    f"For this 4ONM setup the anchor selection must resolve to exactly one Cys87 SG atom; "
                    f"selection '{BS_SELECTION_STRING}' returned {len(bs_idxs)} atoms: {bs_idxs.tolist()}")
            anchor_atom = pdb.top.atom(int(bs_idxs[0]))
            if anchor_atom.name != 'SG' or anchor_atom.residue.name != 'CYS' or anchor_atom.residue.resSeq != 87:
                raise ValueError(f"Unexpected anchor atom: {anchor_atom}")
            print(f"Anchor before water deletion: index={int(bs_idxs[0])} atom={anchor_atom} resSeq={anchor_atom.residue.resSeq}")
            COM = pdb.xyz[0,bs_idxs].mean(axis=0)
    
        # find water atoms to delete
        to_delete = findCloseWaterAtoms(pdb, COM, n_waters)
    
        # delete them from the PSF and PDB
        new_psf = removeFromPSF(psf,to_delete,verbose=False)
        new_pdb = removeFromPDB(pdb,to_delete)

        system_pos = new_pdb.xyz[0]
    
        # rebuild bs_idxs in case the indices changed after deletion
        if len(BS_SELECTION_STRING) > 0:
            bs_idxs = new_pdb.topology.select(BS_SELECTION_STRING)
            if len(bs_idxs) != 1:
                raise ValueError(f"Anchor changed unexpectedly after water deletion: {bs_idxs.tolist()}")
            anchor_atom = new_pdb.topology.atom(int(bs_idxs[0]))
            print(f"Anchor after water deletion: index={int(bs_idxs[0])} atom={anchor_atom} resSeq={anchor_atom.residue.resSeq}")
            print("NOTE: Cys is left protonated; no C-S bond or protein topology modification is introduced.")
            
        prot_idxs = new_pdb.top.select('protein')
        bb_idxs = new_pdb.top.select('protein and backbone')

        n_system = new_pdb.n_atoms

        # indices of ghost particles in the topology
        ghost_particle_idxs = list(range(n_system,(n_system+n_ghosts)))

        new_psf.setBox(BOX_LENGTHS[0] * unit.nanometers,
                       BOX_LENGTHS[1] * unit.nanometers,
                       BOX_LENGTHS[2] * unit.nanometers)
        
        params = read_params(TOPPAR_STR, INPUTS_PATH)
        system = new_psf.createSystem(params,
                                      nonbondedMethod=omma.forcefield.CutoffPeriodic,
                                      nonbondedCutoff=1*unit.nanometers,
                                      constraints=omma.forcefield.HBonds)

        sys_nb_params = nb_params_from_charmm_psf(new_psf)
        system, new_top = add_ghosts_to_system(system, new_psf.topology, n_ghosts, GHOST_MASS)
        
        system, exclusion_list = add_ghosts_to_nb_forces(system, n_ghosts, n_system, gg_nb_excl_list=[])

        system = add_gs_forces(system,
                               system_atom_idxs=list(range(n_system)),
                               ghost_idxs=ghost_particle_idxs,
                               initial_attr=init_attr,
                               group_num=systemghost_group,
                               sys_attr=sys_nb_params,
                               nb_exclusion_list=exclusion_list,
                               elec_scale=1.0)

    if len(bs_idxs) > 0:
        system = add_custom_cbf(system, gg_com_group, ghost_particle_idxs, bs_idxs, init_attr)
    else:
        system = add_custom_cbf_com(system, gg_com_group, ghost_particle_idxs, COM, init_attr, strength=5000.)

    e2e_mlforce_idx = None
    if MAX_FORCE_SCALE*MLFORCE_SCALE[0] != 0:
        if mlforce_type == "direct":
            e2e_mlforce = mlforce.PyTorchForceE2EDirect(file=mlforce_model_path,
                                                        particleIndices=mlforce.vectori(ghost_particle_idxs),
                                                        signalForceWeights=mlforce.vectord([0.,0.,0.,0.]),
                                                        scale=MAX_FORCE_SCALE*MLFORCE_SCALE[0],
                                                        atomTypes=mlforce.vectori(mlforce_inputs['atom_types']),
                                                        edgeIndices=mlforce.vectorii(mlforce_inputs['edge_idxs']),
                                                        edgeTypes=mlforce.vectori(mlforce_inputs['edge_types']),
                                                        useAttr=False)
        elif mlforce_type == "diffconf":
            e2e_mlforce = mlforce.PyTorchForceE2EDiffConf(mlforce_model_path,
			                                  mlforce.vectori(ghost_particle_idxs),
			                                  mlforce.vectord([0.,0.,0.,0.]),
			                                  MAX_FORCE_SCALE*MLFORCE_SCALE[0],
			                                  mlforce.vectori(mlforce_inputs['atoms'].tolist()),
                                                          mlforce.vectorii(mlforce_inputs['bonds'].tolist()),
                                                          mlforce.vectorii(mlforce_inputs['angles'].tolist()),
                                                          mlforce.vectorii(mlforce_inputs['propers'].tolist()),
                                                          mlforce.vectorii(mlforce_inputs['impropers'].tolist()),
                                                          mlforce.vectorii(mlforce_inputs['pairs'].tolist()),
                                                          mlforce.vectorii(mlforce_inputs['tetras'].tolist()),
                                                          mlforce.vectorii(mlforce_inputs['cistrans'].tolist()),
                                                          mlforce.vectorff(mlforce_inputs['encoding'].tolist()))
        elif mlforce_type == "attrdiff":
            e2e_mlforce = mlforce.PyTorchForceE2E(file=mlforce_model_path,
                                                  particleIndices=mlforce.vectori(ghost_particle_idxs),
                                                  signalForceWeights=mlforce.vectord([sf_weights[0],sf_weights[1],sf_weights[2],sf_weights[3]]),
                                                  scale=MAX_FORCE_SCALE*MLFORCE_SCALE[0],
                                                  offset=0.0,
                                                  useLambda=False,
                                                  useEdges=False,
                                                  useTime=True,
                                                  useAngstroms=True)
        else:
            raise ValueError("Unknown mlforce type!")


        # FT-GBSA 2: identify LEVI separately from the correction.
        e2e_mlforce.setName("FT_LEVI")
        e2e_mlforce.setForceGroup(mlforce_group)
        e2e_mlforce_idx = system.addForce(e2e_mlforce)

    if not vacuum: #NEW
        init_positions = gen_init_pos(n_ghosts, COM, WIDTH, system_pos, MIN_DIST, 0.8*GG_MIN_DIST)
    else:
        init_positions = gen_init_pos(n_ghosts, COM, WIDTH, [], MIN_DIST, 0.8*GG_MIN_DIST)


    if n_system > 0:
        # append to position array
        pos = np.append(system_pos, init_positions, axis=0)
    else:
        pos = init_positions

    ## add the ghost-ghost nonbonded forces
    if gg_nb_type == 'full':
        system, gg_force_idx = add_gg_nb_force(system,
                                               n_ghosts=n_ghosts,
                                               n_part_system=n_system,
                                               group_num=ghostghost_nb_group,
                                               gg_min_dist=GG_MIN_DIST,
                                               initial_charges=init_attr['charge'],
                                               nb_exclusion_list=exclusion_list,
                                               weak_elec_scale=gg_escale,
                                               gg_epsilon=gg_epsilon,
                                               repulsive_only=False,
                                               gg_nb_scale=1.0,
                                               params={'use_global':0.0,
                                                       'diff_sigma':diff_sigma})
    elif gg_nb_type == 'nb12':
        system, gg_force_idx = add_gg_nb12_force(system,
                                                 n_ghosts=n_ghosts,
                                                 n_part_system=n_system,
                                                 group_num=ghostghost_nb_group,
                                                 gg_min_dist=GG_MIN_DIST,
                                                 initial_charges=init_attr['charge'],
                                                 nb_exclusion_list=exclusion_list,
                                                 weak_elec_scale=gg_escale,
                                                 gg_epsilon=gg_epsilon,
                                                 repulsive_only=False,
                                                 gg_nb_scale=1.0,
                                                 params={'use_global':0.0,
                                                         'diff_sigma':diff_sigma})
    elif gg_nb_type == 'nb12_nocharge':
        system, gg_force_idx = add_gg_nb12_nocharge_force(system,
                                                          n_ghosts=n_ghosts,
                                                          n_part_system=n_system,
                                                          group_num=ghostghost_nb_group,
                                                          gg_min_dist=GG_MIN_DIST,
                                                          nb_exclusion_list=exclusion_list,
                                                          gg_epsilon=gg_epsilon,
                                                          gg_nb_scale=1.0,
                                                          params={'use_global':0.0,
                                                                  'diff_sigma':diff_sigma})
    else:
        raise ValueError(f'Invalid ghost-ghost nonbonded type: {gg_nb_type}')


    # Continuity forces
    if cont_force_k > 0:

        # Samik comments: This part should be exactly same as the non-covalent ghost    
        # 1. Ordinary ghost-ghost connectivity similar to what we 
        ghost_cont_force = ContForce()
        ghost_cont_force.addBond(
            ghost_particle_idxs,
            len(ghost_particle_idxs),
            cont_force_dist,
            cont_force_k
        )
        system.addForce(ghost_cont_force)

        # 2. pseudo-covalent connection: Cys87-SG with ghost 0
        if len(bs_idxs) != 1:
            raise ValueError(
                f"Expected exactly one Cys-SG anchor, "
                f"but got {len(bs_idxs)} atoms: {bs_idxs}"
            )

        sg_idx = int(bs_idxs[0])

        # First ghost in the FlexibleTopology molecule
        anchor_ghost_local_idx = 0
        anchor_ghost_idx = ghost_particle_idxs[anchor_ghost_local_idx]

        anchor_cont_force = ContForce()
        anchor_cont_force.addBond(
            [sg_idx, anchor_ghost_idx],
            2,
            cont_force_dist,
            cont_force_k
        )
        system.addForce(anchor_cont_force)

        print(
            f"Ghost continuity: {len(ghost_particle_idxs)} ghosts, "
            f"d={cont_force_dist} nm, k={cont_force_k}"
        )
        print(
            f"Pseudo-covalent anchor: "
            f"SG system index={sg_idx} <--> "
            f"ghost local index={anchor_ghost_local_idx}, "
            f"system index={anchor_ghost_idx}; "
            f"d={cont_force_dist} nm, k={cont_force_k}"
        )

    if BAROSTAT_TYPE != 'none':
        if BAROSTAT_TYPE == 'membrane':
            SURF_TEN = config['forces'].getfloat('barostat_membrane_surface_tension') #* unit.bar * unit.nanometers
            barostat = omm.MonteCarloMembraneBarostat(PRESSURE, SURF_TEN, TEMPERATURES[1], omm.MonteCarloMembraneBarostat.XYIsotropic, omm.MonteCarloMembraneBarostat.ZFree)
        else:
            barostat = omm.MonteCarloBarostat(PRESSURE, TEMPERATURES[1])     # add this to the system after heating step 0


    if USE_ATTR_FORCE:
        print("Adding attr_force..")
        system = add_attr_force(system,
                                n_ghosts=n_ghosts,
                                group_num=ghostghost_nb_group,
                                initial_attr=init_attr)

    # FT-GBSA 3: attach once, before the first OpenMM Context.
    # A separate scalar term, independent of LEVI/nbforce heating schedules.
    # The force survives every stage's Simulation/Context rebuild.
    gbsa_reference = add_gbsa_reference_force(
        system=system, ghost_indices=ghost_particle_idxs, initial_attr=init_attr,
        config=config, output_dir=OUTPUTS_PATH, barostat_type=BAROSTAT_TYPE,
        lambda_bounds=TMP_BOUNDS['lambda'], signal_force_weights=sf_weights,
        sigma_min_nm=min(TMP_BOUNDS['sigma'][0]))

    if os.environ.get("FT_GBSA_VALIDATE", "0") == "1":
        validation_stage = int(os.environ.get("FT_GBSA_VALIDATE_STAGE", "0"))
        if gbsa_reference is None or not 0 <= validation_stage < len(TEMPERATURES):
            raise ValueError("Validation requires enabled GBSA and a valid stage index")

    platform = omm.Platform.getPlatformByName('CUDA')
    prop = dict(CudaPrecision='single')

    print("Forces:")
    for f in system.getForces():
        print(f)

    integrator = CustomHybridIntegratorRestrictedChargeVariance(n_ghosts,
                                                                TEMPERATURES[0],
                                                                FRICTION_COEFFICIENT,
                                                                TIMESTEP,
                                                                attr_fric_coeffs=coeffs,
                                                                attr_bounds=BOUNDS,
                                                                const_charge=NET_CHARGE,
                                                                max_charge_variance=MAX_CHARGE_VARIANCE[0])

    print("Building first simulation..")
    simulation = omma.Simulation(new_top, system, integrator, platform, prop)
    simulation.context.setPositions(pos)

    print("Minimizing energy..")
    print('Before min: E=', simulation.context.getState(getEnergy=True).getPotentialEnergy())
    simulation.minimizeEnergy(tolerance=MIN_TOL ,maxIterations=MIN_MAXITR)
    print('After min: E=', simulation.context.getState(getEnergy=True).getPotentialEnergy())
    
    print("Getting latest state..")
    latest_state = simulation.context.getState(getPositions=True,enforcePeriodicBox=True)
    latest_par = getParameters(simulation, n_ghosts, get_assignment=False)

    omma.PDBFile.writeFile(new_top, latest_state.getPositions(), open(osp.join(OUTPUTS_PATH,f'minimized_pos.pdb'),'w'))

    for tmp_idx, temp in enumerate(TEMPERATURES):
        print(f"Round {tmp_idx}")
        print("Making a new integrator..")
        if USE_FINAL[tmp_idx]:
            MCV = MAX_CHARGE_VARIANCE[1]
            current_bounds = FINAL_BOUNDS
            print(f"Using final bounds for step {tmp_idx}..")
        else:
            MCV = MAX_CHARGE_VARIANCE[0]
            current_bounds = BOUNDS
            print(f"Using standard bounds for step {tmp_idx}..")
        integrator = CustomHybridIntegratorRestrictedChargeVariance(n_ghosts,
                                                                    temp,
                                                                    FRICTION_COEFFICIENT,
                                                                    TIMESTEP,
                                                                    attr_fric_coeffs=coeffs,
                                                                    attr_bounds=current_bounds,
                                                                    const_charge=NET_CHARGE,
                                                                    max_charge_variance=MCV)

        if tmp_idx == 0: # restrain all system atoms
            if first_step_prot_restr:
                box_sizes = np.zeros((3))
                box_sizes[0] = system.getDefaultPeriodicBoxVectors()[0][0].value_in_unit(unit.nanometers)
                box_sizes[1] = system.getDefaultPeriodicBoxVectors()[1][1].value_in_unit(unit.nanometers)
                box_sizes[2] = system.getDefaultPeriodicBoxVectors()[2][2].value_in_unit(unit.nanometers)

                positions = simulation.context.getState(getPositions=True,enforcePeriodicBox=True).getPositions()
                prot_restr_force = build_protein_restraint_force(positions,prot_idxs,bb_idxs,box_sizes)
                prot_restr_force.setName("FT_initial_protein_restraint")
                prot_restr_force_idx = system.addForce(prot_restr_force)
        elif tmp_idx == 1:  # add barostat
            if BAROSTAT_TYPE != 'none':
                barostat.setDefaultTemperature(temp)
                barostat_idx = system.addForce(barostat)
        else:  # set the temperature of the barostat
            if BAROSTAT_TYPE != 'none':
                system.getForce(barostat_idx).setDefaultTemperature(temp)

        # FT-GBSA 4: replace only LEVI during schedule changes.
        if remove_force_by_name(system, "FT_LEVI"):
            print("Removing old mlforce..")
            # Find by name: earlier removals can shift stored force indices.

        e2e_mlforce_idx = None
        if MAX_FORCE_SCALE*MLFORCE_SCALE[tmp_idx] != 0:
            print("Defining new mlforce..")
            if mlforce_type == "direct":
                e2e_mlforce = mlforce.PyTorchForceE2EDirect(file=mlforce_model_path,
                                                            particleIndices=mlforce.vectori(ghost_particle_idxs),
                                                            signalForceWeights=mlforce.vectord([0.,0.,0.,0.]),
                                                            scale=MAX_FORCE_SCALE*MLFORCE_SCALE[tmp_idx],
                                                            atomTypes=mlforce.vectori(mlforce_inputs['atom_types']),
                                                            edgeIndices=mlforce.vectorii(mlforce_inputs['edge_idxs']),
                                                            edgeTypes=mlforce.vectori(mlforce_inputs['edge_types']),
                                                            useAttr=False)
            elif mlforce_type == "diffconf":
                e2e_mlforce = mlforce.PyTorchForceE2EDiffConf(mlforce_model_path,
			                                      mlforce.vectori(ghost_particle_idxs),
			                                      mlforce.vectord([0.,0.,0.,0.]),
			                                      MAX_FORCE_SCALE*MLFORCE_SCALE[tmp_idx],
			                                      mlforce.vectori(mlforce_inputs['atoms'].tolist()),
                                                              mlforce.vectorii(mlforce_inputs['bonds'].tolist()),
                                                              mlforce.vectorii(mlforce_inputs['angles'].tolist()),
                                                              mlforce.vectorii(mlforce_inputs['propers'].tolist()),
                                                              mlforce.vectorii(mlforce_inputs['impropers'].tolist()),
                                                              mlforce.vectorii(mlforce_inputs['pairs'].tolist()),
                                                              mlforce.vectorii(mlforce_inputs['tetras'].tolist()),
                                                              mlforce.vectorii(mlforce_inputs['cistrans'].tolist()),
                                                              mlforce.vectorff(mlforce_inputs['encoding'].tolist()))
            elif mlforce_type == "attrdiff":
                e2e_mlforce = mlforce.PyTorchForceE2E(file=mlforce_model_path,
                                                      particleIndices=mlforce.vectori(ghost_particle_idxs),
                                                      signalForceWeights=mlforce.vectord([sf_weights[0],sf_weights[1],sf_weights[2],sf_weights[3]]),
                                                      scale=MAX_FORCE_SCALE*MLFORCE_SCALE[tmp_idx],
                                                      offset=0.0,
                                                      useLambda=False,
                                                      useEdges=False,
                                                      useTime=True,
                                                      useAngstroms=True)
            else:
                raise ValueError("Unknown mlforce type!")

            print("Adding new mlforce to system..")
            e2e_mlforce.setName("FT_LEVI")
            e2e_mlforce.setForceGroup(mlforce_group)
            e2e_mlforce_idx = system.addForce(e2e_mlforce)
        else:
            print("Skipping mlforce add (zero force scale)")
                
        print("Making a new simulation object..")
        simulation = omma.Simulation(new_top, system, integrator, platform, prop)

        # use switching parameter to adjust gg_nb_scale
        if gg_nb_type != 'excl':
            simulation.context.setParameter("gg_nb_scale",NB_FORCE_SCALE[tmp_idx])
        if use_global is not None:
            simulation.context.setParameter("use_global",use_global[tmp_idx])
        simulation.context.setParameter("diff_sigma",diff_sigma)

        print("Setting the state..")
        simulation.context.setState(latest_state)
        setParameters(simulation, latest_par)            

        H5REPORTER_FILE = osp.join(OUTPUTS_PATH,f'traj{tmp_idx}.h5')        
        simulation.reporters.append(H5Reporter(H5REPORTER_FILE,
                                               reportInterval=REPORT_STEPS[tmp_idx],
                                               coordinates=False,
                                               velocities=False,
                                               assignments=False,
                                               global_variables=True,
                                               global_variable_forces=True,
                                               groups=pe_report_group,
                                               num_ghosts=n_ghosts))
        
        simulation.reporters.append(omma.dcdreporter.DCDReporter(osp.join(OUTPUTS_PATH,f'heating{tmp_idx}.dcd'),
                                                                 REPORT_STEPS[tmp_idx]))

        simulation.reporters.append(omma.StateDataReporter(osp.join(OUTPUTS_PATH,f'heat_SDR_out{tmp_idx}.csv'),
                                                           REPORT_STEPS[tmp_idx],
                                                           step=True,
                                                           potentialEnergy=True,
                                                           temperature=True))
    
        # FT-GBSA 5: report the correction and optionally validate this stage.
        append_gbsa_reporter(
            simulation, gbsa_reference,
            osp.join(OUTPUTS_PATH, f'gbsa_reference{tmp_idx}.csv'),
            REPORT_STEPS[tmp_idx])

        # Opt-in numerical check: ten real MD steps at the selected stage, then exit.
        if os.environ.get("FT_GBSA_VALIDATE", "0") == "1":
            from ft_gbsa.validation import run_validation_if_requested
            run_validation_if_requested(simulation, gbsa_reference, OUTPUTS_PATH, tmp_idx)

        print("Running dynamics..")
        start_step = simulation.currentStep
        simulation.step(NUM_STEPS[tmp_idx])
        observed_steps.append(simulation.currentStep - start_step)

        print("Saving state..")
        latest_state = simulation.context.getState(getPositions=True,enforcePeriodicBox=True)
        latest_par = getParameters(simulation, n_ghosts, get_assignment=False)

        if tmp_idx == 0 and first_step_prot_restr:
            remove_force_by_name(system, "FT_initial_protein_restraint", required=True)

    mark_complete(OUTPUTS_PATH, NUM_STEPS, observed_steps)
