# OBC2 and ACE: equations and parameters

This entire physics is probably better represented in slides. Ask for them if you can not comprehend some of the equations here.

Differentiable OBC2/ACE aqueous-reference correction for Flexible Topology.

Purpose and interpretation
--------------------------
Flexible Topology (FT) evolves ghost coordinates and continuous attributes,
including charge q_i, Lennard-Jones size sigma_i, and well depth epsilon_i.
This module estimates the hydration contribution of the instantaneous ghost
candidate considered alone in a continuum aqueous environment. It combines
OBC2 generalized Born electrostatics with the OpenMM-style ACE nonpolar area
surrogate, then returns the design correction

    G_hyd = G_polar + G_ACE
    Vcorr = -alpha_corr * G_hyd
    U_new = U_existing_FT + Vcorr.

The code parameter ``alpha`` denotes alpha_corr. The minus sign subtracts an
isolated aqueous reference: favorable negative hydration becomes a positive
penalty. This sign and tunable strength are our FT design construction, not
part of the usual positive addition of a GBSA potential to a vacuum solute.
Explicit protein, water, ions, LEVI, continuity forces and pocket confinement
remain in the parent simulation. Protein and solvent atoms are not included
in the sums below and do not occlude the reference cavity. A rigid translation
of a connected candidate leaves this reference unchanged, so it supplies no
restoring force toward the pocket; confinement remains necessary.

This analytic PyTorch module has no trained neural-network weights. Autograd
provides derivatives through its equations, and TorchScript supplies the
interface expected by mlforce_ft. G_hyd is a conformation-conditioned hydration
estimate, not the complete aqueous molecular free energy: conformational
averaging, intrinsic molecular energy and entropy are not integrated out.
Vcorr is neither an exact Zwanzig/FEP calculation nor a standard binding free
energy, and its ability to improve FT designs requires separate validation.

Notation, units and inputs
-------------------------
Every i,j sum refers only to the N ghosts, in the same order as the driver.
Coordinates x, sigma, cavity radius a, offset radius o, descreening radius s,
Born radius B and pair distances are in nm. q is the numerical charge in units
of e, and energies are in kJ/mol. Dielectric constants are dimensionless
relative permittivities; they are unrelated to the LJ well depth epsilon.
The plugin supplies positions in angstrom and signals [q_e, epsilon_kJ/mol,
sigma_nm]; forward_scale converts positions by 0.1. batch and tim are accepted
for interface compatibility but ignored. LJ epsilon does not enter this
baseline hydration estimate; an explicit zero path supplies its zero gradient.
The adapter requires lambda=1. No partial-activation model is defined here.

Calculation sequence: equations implemented in energy_components
----------------------------------------------------------------
(1) In legacy radius_mode=sigma map FT size to a cavity. In radius_mode=fixed
use fixed_radius_nm for every site instead (carbon pilot: 0.170 nm, c_s=0.72),
independent of physical LJ sigma. In both modes compute OBC descreening radii:

    a_i = c_sigma * sigma_i + c0
    o_i = a_i - d0
    s_i = c_s * o_i.

c0 is radius_offset_nm, NOT obc_offset_nm. The latter is d0 and is subtracted.
Neither sigma nor a is the final Born radius. All allowed a_i must exceed d0.

(2) Form minimum-image displacements for the stored orthorhombic cell:

    dx_ij,k = x_i,k - x_j,k
    dx_MI_ij,k = dx_ij,k - L_k * round(dx_ij,k / L_k)
    r_ij = sqrt(sum_k(dx_MI_ij,k**2) + delta**2).

k runs over x,y,z. A cubic box simply has Lx=Ly=Lz. The small delta is numerical
softening, not a physical contact radius. This geometry unwraps pair distances;
it does not compute solvation of an infinite periodic array of candidates.
The candidate must fit within a consistent connected minimum-image geometry.

(3) Estimate the HCT-type pairwise descreening integral [1,2], using the exact
algebraic variant in OpenMM's internal GBSAOBC2Force [4]:

    U_ij = r_ij + s_j
    L_ij = max(o_i, abs(r_ij - s_j))
    J_ij = H(r_ij+s_j-o_i)/2 * (
        1/L_ij - 1/U_ij
        + (r_ij-s_j**2/r_ij)*(1/U_ij**2-1/L_ij**2)/4
        + log(L_ij/U_ij)/(2*r_ij))
    I_i = sum_{j != i} J_ij
    psi_i = o_i * I_i.

H is one for a nonnegative argument and zero otherwise. I_i has inverse-nm
units. psi_i is dimensionless descreening, NOT a PB electrostatic potential.
Self descreening is excluded. With full_engulfment=True add 1/o_i-1/L_ij
to J_ij when s_j-r_ij > o_i, as in OpenMM ReferenceObc.cpp (8.1.1).
The legacy default False omits this complete-shell contribution. The condition
cannot activate with one uniform radius and c_s <= 1.

(4) Compute the OBC2 Born radius [3, Eq. 6 with the Eq. 8 coefficients]:

    B_i = 1 / (1/o_i - tanh(A*psi_i - Bc*psi_i**2 + C*psi_i**3)/a_i)
    (A, Bc, C) = (1.0, 0.8, 4.85).

These fixed coefficients are not alpha_corr, c_s, or the ACE coefficient.
In particular, Bc=0.8 and screening_scale=0.8 are different quantities.

(5) Calculate the generalized Born polar energy [3,4]:

    f_ij = sqrt(r_ij**2 + B_i*B_j*exp(-r_ij**2/(4*B_i*B_j))), i != j
    f_ii = B_i  (handled separately, without the softened self distance)
    D(f) = 1/eps_in - exp(-kappa*f)/eps_out
    G_polar = -K_e/2 * sum_i sum_j D(f_ij)*q_i*q_j/f_ij.

The ordered double sum includes every self term and both orders of each cross
pair; the factor 1/2 accounts for that convention. K_e=138.935485 converts to
kJ/mol for q in numerical e units and lengths in nm. kappa=0 gives the usual
unscreened dielectric factor 1/eps_in-1/eps_out. The optional exponential salt
term follows OpenMM's internal GB energy expressions, not a PB solver.

(6) Calculate the ACE nonpolar surrogate [4]:

    A_eff = 4*pi * sum_i (a_i+r_p)**2 * (a_i/B_i)**6
    G_ACE = gamma_SA * A_eff.

r_p is probe_radius_nm, the solvent-size parameter. It is added only in this
ACE expression, not to the cavity used to compute Born radii. (a_i/B_i)**6
uses electrostatic burial as an exposure proxy; it is not a bounded exposed
fraction and is not clipped. A_eff is in nm**2, but is not geometric rolling-
probe SASA or a polar-surface-area descriptor. No independent polar SASA is
calculated. A constant nonpolar offset b is omitted: at fixed ghost count a
fixed constant changes neither coordinate nor attribute forces.

"ACE" here is OpenMM's name for this nonpolar surrogate. The original
analytical continuum electrostatics framework [5] is broader. Its complete
Gaussian-density polarization model is not implemented: our polar term is
OBC2. MM-PBSA/GBSA motivates the separation of polar/nonpolar solvation, but
this code does not perform an endpoint complex-minus-receptor-minus-ligand
calculation or copy MM-PBSA's geometric SASA estimator.

Parameter dictionary: symbol, baseline value and provenance
-----------------------------------------------------------
Physical-model options are read by integration.py from [gbsa_reference].
Their constructor defaults and meanings are:

* radius_mode = "sigma" is the legacy default; "fixed" uses fixed_radius_nm
  instead, with a zero GBSA sigma partial. A carbon baseline borrows the
  tabulated carbon radius (0.170 nm) and OBC screening (0.72) for all sites.
  Uniform use is an FT hypothesis, not a validated assignment across atom types.
* full_engulfment = False is the legacy default. True includes the complete
  shell term in (3). This is a choice of integral, not a fitted coefficient.
* radius_sigma_scale = c_sigma = 2**(1/6)/2 = 0.5612310241546865.
  Our FT-specific mapping. For identical LJ sites r_min=2**(1/6)*sigma;
  assigning half that center-to-center separation to each site motivates a.
  This geometric argument does not establish the correct dielectric cavity.
* radius_offset_nm = c0 = 0 nm.
  Our additive cavity-mapping option, initially zero. It is not an OBC constant.
* obc_offset_nm = d0 = 0.009 nm = 0.09 angstrom.
  Conventional OBC radius reduction retained from [3,4].
* screening_scale = c_s = 0.8 (dimensionless).
  Our provisional uniform ghost descreening factor. Conventional GB models
  assign atom-dependent scales; 0.8 is not a universal OBC2 value or salt term.
* solute_dielectric = eps_in = 1; solvent_dielectric = eps_out = 78.5.
  Conventional OpenMM aqueous GB defaults [4]. The interior is the isolated
  candidate cavity, not the protein. The exterior is the continuum solvent.
  These values are fixed reference settings, not updated with heating stages.
* kappa_nm_inv = kappa = 0 inverse nm.
  The optional salt-screening form comes from [4]; zero selects no continuum
  salt screening. Explicit ions do not automatically set kappa. For a salted
  reference choose it consistently with ionic strength, T and permittivity.
* surface_coefficient_kj_mol_nm2 = gamma_SA = 28.3919551/(4*pi).
  OpenMM's internal ACE coefficient [4], approximately 2.25936 kJ/mol/nm**2
  or 0.0054 kcal/mol/angstrom**2. The adapter uses the rounded 2.25936 value;
  metadata records the value actually supplied. This effective nonpolar model
  coefficient is not macroscopic water surface tension.
* probe_radius_nm = r_p = 0.14 nm = 1.4 angstrom.
  OpenMM ACE solvent radius [4]; called solvent_radius in OpenFF's example [6].
* distance_softening_nm = delta = 1e-6 nm.
  Our numerical regularization. Keep it small; assess convergence if necessary.
  Finite energies at overlap do not validate the chemistry of overlapping sites.
* alpha = alpha_corr = 1 (dimensionless).
  Our uncalibrated strength for negative aqueous-reference subtraction. It is
  independent of LEVI's force_scale and of the fixed OBC coefficient A=1.
* n_ghosts = N and box_lengths_nm = (Lx,Ly,Lz).
  Simulation inputs, not fitted GB parameters. The adapter obtains N from the
  driver's config-defined ghost list and lengths from the constructed System.
  Constructor values 25 and (7.9,7.9,7.9) are standalone defaults only.

Constants such as 1/2 in the ordered GB sum, 4 in its exponential, the ACE
sixth power and 4*pi are parts of the selected functional forms. The matrix
``off_diagonal`` removes self pairs where needed, not the polar self energy.
See the constructor docstring for domain checks and individual input units.

Calibration and limits of transferability
----------------------------------------
For an isolated charged site with kappa=0, B=a-d0 and
G_polar=-K_e/2*(1/eps_in-1/eps_out)*q**2/(a-d0). Smaller assigned cavities
therefore strengthen favorable hydration and its positive subtraction penalty.
The full candidate also has cross and ACE terms. Size and charge can compensate
for each other during optimization; inspect both, including boundary saturation.

Start by retaining conventional OBC/ACE constants and c0=0. Assess the cavity
mapping against established GB radii for representative, consistently LJ-
parameterized molecules. Then compare matched frozen-candidate hydration
energies/differences or attribute gradients with independent aqueous references
across charge, size and compactness. A PB calculation using the very same
arbitrary cavity tests the GB approximation, not the physical cavity mapping.
Explicit-water free-energy references require an appropriate thermodynamic
path and adequate sampling. Fit mapping/screening before assessing alpha's
balance against existing FT terms; pocket retention alone is not calibration.

A fixed-topology GB model normally supplies per-atom cavity radii and scales
directly, without radius_sigma_scale. Its Born radii still evolve with geometry.
This class remains ghost-specific and always applies the continuous mapping.
It also lacks an epsilon-dependent nonpolar dispersion model. Very small
allowed sigma can give large gradients even when a>d0 passes the domain check.

Autograd differentiates one scalar within smooth branches. Minimum images,
max/abs and descreening selection are piecewise, not globally smooth. The
adapter's nonunit signal weights subsequently multiply attribute derivatives
outside this scalar; see integration.py for their distinct interpretation.

References and exact implementation relationship
------------------------------------------------
[1] Hawkins, Cramer, Truhlar (1995), Chemical Physics Letters 246, 122-129,
    "Pairwise solute descreening of solute charges from a dielectric medium."
    https://doi.org/10.1016/0009-2614(95)01082-K
[2] Hawkins, Cramer, Truhlar (1996), Journal of Physical Chemistry 100,
    19824-19839, "Parametrized Models of Aqueous Free Energies of Solvation
    Based on Pairwise Descreening of Solute Atomic Charges from a Dielectric
    Medium." https://doi.org/10.1021/jp961710n
[3] Onufriev, Bashford, Case (2004), Proteins 55, 383-394, "Exploring Protein
    Native States and Large-Scale Conformational Changes with a Modified
    Generalized Born Model." https://doi.org/10.1002/prot.20033
    Page 385: Eq. 6 is the tanh rescaling; Eq. 8 gives OBC2 coefficients.
    https://people.cs.vt.edu/~onufriev/PUBLICATIONS/GBAO.pdf
[4] OpenMM theory, GBSAOBCForce (OBC2 and ACE), and audited OpenMM 8.6.1
    openmm.app.internal.customgbforces.GBSAOBC2Force / _createEnergyTerms.
    https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html#gbsaobcforce
    Our numerical reference is this internal implementation without a cutoff,
    with SA='ACE' and matching radii/scales; not every historical GB example.
[5] Schaefer and Karplus (1996), Journal of Physical Chemistry 100, 1578-1599,
    "A Comprehensive Analytical Treatment of Continuum Electrostatics."
    https://doi.org/10.1021/jp9521621 (broader ACE framework).
[6] OpenFF SMIRNOFF v0.2 specification, GBSA section:
    https://docs.openforcefield.org/projects/toolkit/en/0.2.0/smirnoff.html
    Lists OBC2, but its XML example selects OBC1 and atom-specific radius/scale;
    the historical page marks this functionality as not yet implemented there.
    We do not load that XML or use its chemical-perception parameter assignment.
[7] Srinivasan et al. (1998), JACS 120, 9401-9409, "Continuum Solvent Studies
    of the Stability of DNA, RNA, and Phosphoramidate-DNA Helices."
    https://doi.org/10.1021/ja981844+
    https://casegroup.rutgers.edu/lnotes/ccb550/a_vs_b.pdf
    Section 4.2.2 uses earlier GB/HCT electrostatics; section 4.3 separately
    uses geometric surface area. It motivates the decomposition but does not
    prescribe our later OBC2/ACE equations or continuous ghost parameters.

Implementation checks, calibration limits and plugin execution details are
also recorded in README.md.
