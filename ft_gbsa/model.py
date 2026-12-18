"""Ghost-only OBC2 and ACE aqueous reference. forward_scale accepts Å and returns
-alpha*(Gpolar+GACE) in kJ/mol. energy_components accepts nm. No learned parameters.

Technical reference: docs/physics.md.
"""

# Optional Python implementation. The backend=libtorch path compiles matching
# methods from native/gbsa_methods.ts with the external LibTorch installation;
# it does not import this module. See README.md for the no-Python-torch route.
import math
from typing import List, Sequence, Tuple

import torch
from torch import Tensor, nn


class GhostGBSAReference(nn.Module):
    """OBC2 polar and ACE nonpolar reference with conservative scalar gradients.
    
    Use the same ghost ordering for coordinates, charges and sigma. The model
    contains only the isolated candidate. Its fixed orthorhombic box supplies
    minimum-image distances; changing or triclinic cells are unsupported.
    A connected candidate should fit within a consistent minimum-image geometry.
    
    Attributes
    ----------
    box_nm : torch.Tensor, shape (3,)
        Fixed orthorhombic lengths in nm, stored as a float64 buffer.
    off_diagonal : torch.Tensor, shape (n_ghosts, n_ghosts)
        Float64 mask excluding self pairs from descreening and pair energy.
    coulomb_kj_mol_nm : float
        138.935485, the audited OpenMM Coulomb conversion factor for numerical
        charges in units of e, distances in nm and energies in kJ/mol.
    
    Notes
    -----
    The parameterized cavity radius a_i is distinct from Born radius B_i and
    Lennard--Jones sigma_i. Default sigma-to-cavity mapping is exploratory;
    standard atom-type-specific GB parameters have not been assigned to ghosts.
    Float64 internal arithmetic improves cancellation near overlap. The plugin
    scalar and input gradients retain the input precision at the interface.
    
    One scalar supplies coordinate, q and sigma derivatives. LJ epsilon has
    exactly zero derivative in this baseline; lambda is fixed at one by the
    adapter. No charge projection or learned-force scaling occurs inside the
    model. Attribute constraints are enforced by the existing FT integrator.
    """

    def __init__(
        self,
        n_ghosts: int = 25,
        box_lengths_nm: Sequence[float] = (7.9, 7.9, 7.9),
        alpha: float = 1.0,
        solute_dielectric: float = 1.0,
        solvent_dielectric: float = 78.5,
        radius_sigma_scale: float = 0.5612310241546865,
        radius_offset_nm: float = 0.0,
        obc_offset_nm: float = 0.009,
        screening_scale: float = 0.8,
        surface_coefficient_kj_mol_nm2: float = 28.3919551 / (4.0 * math.pi),
        probe_radius_nm: float = 0.14,
        distance_softening_nm: float = 1.0e-6,
        kappa_nm_inv: float = 0.0,
        radius_mode: str = "sigma",
        fixed_radius_nm: float = 0.170,
        full_engulfment: bool = False,
    ):
        """Initialize model parameters and fixed geometric buffers.
        
        Parameters
        ----------
        n_ghosts : int, default 25
            Number of isolated candidate sites; must be positive. During FT setup
            the adapter passes len(ghost_indices) from the driver, overriding this
            standalone default. See the module introduction for input provenance.
        box_lengths_nm : sequence of three floats, default (7.9, 7.9, 7.9)
            Fixed positive orthorhombic cell lengths in nm. These supply minimum
            images, not a periodically replicated continuum dielectric calculation.
            The adapter overrides this default with the constructed System box;
            the model does not fetch a changing Context box each force evaluation.
        alpha : float, default 1.0
            Nonnegative dimensionless DESIGN strength in Vcorr=-alpha*(GB+ACE).
            It is distinct from the fixed OBC polynomial coefficient 1.0 and has
            not been calibrated for these continuous ghost attributes.
        solute_dielectric : float, default 1.0
            Positive dimensionless interior relative permittivity used in GB
            electrostatic response; not a Lennard--Jones energy parameter.
        solvent_dielectric : float, default 78.5
            Positive dimensionless bulk relative permittivity. The default is a
            conventional near-room-temperature water value, not a fitted ghost
            parameter or a dynamic function of simulated temperature.
        radius_sigma_scale : float, default 0.5612310241546865
            Positive dimensionless mapping factor c_sigma in a_i=c_sigma*sigma_i+c0.
            The default is 2**(1/6)/2, half the standard LJ minimum-distance factor.
            Choosing this geometry does not calibrate cavity or Born radii. This
            is our FT-specific continuous mapping, not an OBC2 fitted constant;
            see Calibration and limits of transferability in the module introduction.
        radius_offset_nm : float, default 0.0
            Additive mapping offset c0 in nm. Distinct from the OBC offset, which
            is SUBTRACTED from a_i in the descreening model. Keep c0=0 initially
            unless independent reference data justify fitting both slope and offset.
        obc_offset_nm : float, default 0.009
            Positive OBC radius reduction d0 in nm (0.09 angstrom): o_i=a_i-d0.
            Conventional OBC parameter retained from the audited source. Every
            instantaneous mapped cavity radius must exceed this offset.
        screening_scale : float, default 0.8
            Dimensionless descreening-size factor c_s in s_i=c_s*o_i, in (0,1].
            This uniform ghost approximation replaces atom-specific scale factors;
            it is NOT a dielectric constant, salt coefficient, or the unrelated
            fixed quadratic OBC polynomial coefficient that also equals 0.8.
        surface_coefficient_kj_mol_nm2 : float, default 28.3919551/(4*pi)
            Nonnegative energy-per-area scale gamma, in kJ/mol/nm**2. Thus 4*pi*gamma
            equals the exact ACE coefficient used in the audited OpenMM source.
            This default is approximately 2.25936, or 0.0054 kcal/mol/angstrom**2.
            It is a conventional model coefficient, not macroscopic water surface
            tension and not a fit to the continuous ghost representation.
        probe_radius_nm : float, default 0.14
            Nonnegative solvent-size parameter r_p in the ACE factor (a_i+r_p)**2,
            in nm (1.4 angstrom), following OpenMM ACE. It is not added to the
            cavity before calculating Born radii. No geometric rolling-probe
            SASA is calculated.
        distance_softening_nm : float, default 1e-6
            Positive numerical regularizer delta in r=sqrt(|minimum_image|**2+delta**2).
            It is an explicit small modification of distance, not a physical radius
            or hidden hard clamp. Near-coincident evaluations stay finite, without
            establishing validity of overlapping molecular candidates.
        kappa_nm_inv : float, default 0.0
            Nonnegative inverse-nm Debye screening coefficient in exp(-kappa*B)
            and exp(-kappa*f). Zero omits this approximate monovalent salt response.
            Explicit ion concentrations do not automatically set this parameter.
        radius_mode : str
            "sigma" uses the legacy affine mapping; "fixed" assigns the same
            fixed_radius_nm to all sites. The latter has zero GBSA sigma partial.
        fixed_radius_nm : float
            Uniform intrinsic radius in nm, used only in fixed mode.
        full_engulfment : bool
            Include the complete-shell term for a site inside a neighboring
            screening sphere. False preserves the legacy ordered integral.
        
        Raises
        ------
        ValueError
            If constructor settings violate the finite-value or domain checks.
        
        Notes
        -----
        OBC2 polynomial coefficients are fixed at (1.0, 0.8, 4.85), as in the
        2004 OBCII model; they are not the configurable DESIGN alpha or c_s.
        The mapping, uniform c_s and DESIGN strength require validation against
        matched frozen-candidate aqueous references. No fitted constant b is added;
        a fixed b at fixed ghost count contributes no coordinate/attribute forces.
        """
        super().__init__()
        vals = [alpha, solute_dielectric, solvent_dielectric,
                radius_sigma_scale, radius_offset_nm, obc_offset_nm,
                screening_scale, surface_coefficient_kj_mol_nm2,
                probe_radius_nm, distance_softening_nm, kappa_nm_inv]
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError("All model parameters must be finite.")
        if n_ghosts < 1:
            raise ValueError("n_ghosts must be positive.")
        if len(box_lengths_nm) != 3 or not all(
                math.isfinite(float(x)) and float(x) > 0 for x in box_lengths_nm):
            raise ValueError("Use three positive fixed orthorhombic box lengths in nm.")
        if alpha < 0:
            raise ValueError("alpha must be nonnegative for aqueous-reference subtraction.")
        if solute_dielectric <= 0 or solvent_dielectric <= 0:
            raise ValueError("Dielectric constants must be positive.")
        if radius_sigma_scale <= 0 or obc_offset_nm <= 0:
            raise ValueError("radius_sigma_scale and obc_offset_nm must be positive.")
        if not 0 < screening_scale <= 1:
            raise ValueError("Use a fixed OBC screening_scale in (0,1].")
        if surface_coefficient_kj_mol_nm2 < 0 or probe_radius_nm < 0:
            raise ValueError("Surface coefficient and probe radius must be nonnegative.")
        if distance_softening_nm <= 0 or kappa_nm_inv < 0:
            raise ValueError("Positive distance softening and nonnegative kappa are required.")
        if radius_mode not in ("sigma", "fixed") or not isinstance(full_engulfment, bool):
            raise ValueError("Expected radius_mode sigma or fixed and boolean full_engulfment")
        if not math.isfinite(fixed_radius_nm) or (radius_mode == "fixed" and fixed_radius_nm <= obc_offset_nm):
            raise ValueError("Fixed radius must be finite and, when active, exceed obc_offset_nm")
        self.fixed_radius_mode = radius_mode == "fixed"
        self.fixed_radius_nm = float(fixed_radius_nm)
        self.full_engulfment = full_engulfment
        self.n_ghosts = int(n_ghosts)
        self.alpha = float(alpha)
        self.solute_dielectric = float(solute_dielectric)
        self.solvent_dielectric = float(solvent_dielectric)
        self.radius_sigma_scale = float(radius_sigma_scale)
        self.radius_offset_nm = float(radius_offset_nm)
        self.obc_offset_nm = float(obc_offset_nm)
        self.screening_scale = float(screening_scale)
        self.surface_coefficient_kj_mol_nm2 = float(surface_coefficient_kj_mol_nm2)
        self.probe_radius_nm = float(probe_radius_nm)
        self.distance_softening_nm = float(distance_softening_nm)
        self.kappa_nm_inv = float(kappa_nm_inv)
        # Audited OpenMM internal OBC2 constant: q in numerical e units, r in nm.
        # k_e is a unit conversion, unlike the exploratory ghost radius mapping.
        self.coulomb_kj_mol_nm = 138.935485
        self.register_buffer("box_nm", torch.tensor(list(box_lengths_nm), dtype=torch.float64))
        self.register_buffer("off_diagonal", 1.0 - torch.eye(n_ghosts, dtype=torch.float64))

    @torch.jit.export
    def cavity_radii(self, sigma_nm: Tensor) -> Tensor:
        """Assign intrinsic radii from sigma or use one fixed radius for every site.
        
        Parameters
        ----------
        sigma_nm : torch.Tensor, shape (n_ghosts,)
            LJ sigma values in nm, ordered by ghost site. The input dtype/device
            are retained by this affine mapping.
        
        Returns
        -------
        radii_nm : torch.Tensor, shape (n_ghosts,)
            Cavity radii in nm: affine mapping in sigma mode; constant value
            and zero sigma derivative in fixed mode.
            These are not Born radii or chemically typed radii from PDB labels.
        
        Notes
        -----
        This helper does not itself validate shape or the OBC radius domain.
        energy_components checks a_i>d0 before using the returned radii.
        """
        if self.fixed_radius_mode:
            return 0.0 * sigma_nm + self.fixed_radius_nm
        return self.radius_sigma_scale * sigma_nm + self.radius_offset_nm

    @torch.jit.export
    def energy_components(self, positions_nm: Tensor, charges_e: Tensor,
                          sigma_nm: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Evaluate isolated-candidate polar and ACE energies with OBC2 radii.
        
        Parameters
        ----------
        positions_nm : torch.Tensor, shape (n_ghosts, 3)
            Candidate Cartesian positions in nm. Internal float64 arithmetic uses
            the stored fixed orthorhombic box for pairwise minimum images.
        charges_e : torch.Tensor, shape (n_ghosts,)
            Numerical site charges in units of elementary charge e. No neutrality,
            variance projection, rounding, or clipping is applied here.
        sigma_nm : torch.Tensor, shape (n_ghosts,)
            Instantaneous LJ sizes in nm. In sigma mode, the radius/Born/ACE
            chain contributes to sigma derivatives. In fixed mode it does not.
        
        Returns
        -------
        polar : torch.Tensor, scalar
            Float64 OBC2 polar hydration estimate G_GB, in kJ/mol, including self
            energy and all ordered off-diagonal terms with their factor one half.
        nonpolar : torch.Tensor, scalar
            Float64 ACE energy G_ACE, in kJ/mol. It is gamma times an effective
            Born-radius-based area, not gamma times sampled geometric SASA.
        born : torch.Tensor, shape (n_ghosts,)
            Float64 effective Born radii B_i in nm, recomputed from positions/sigma.
        radius : torch.Tensor, shape (n_ghosts,)
            Float64 mapped cavity radii a_i in nm, before subtraction of d0.
        
        Raises
        ------
        AssertionError
            If input tensor shapes or the mapped radius domain are invalid.
        
        Notes
        -----
        For o_i=a_i-d0, s_j=c_s*o_j and softened minimum-image distance r_ij,
        U=r_ij+s_j and L=max(o_i, abs(r_ij-s_j)). The audited ordered descreening
        integral is
        
        I_i=sum(j!=i) H(r_ij+s_j-o_i)/2 * [1/L-1/U
            +(r_ij-s_j**2/r_ij)*(1/U**2-1/L**2)/4
            +log(L/U)/(2*r_ij)].
        
        Here H selects the nonnegative integration region. Its units are inverse nm.
        For psi_i=o_i*I_i, B_i=1/[1/o_i-tanh(psi_i-0.8*psi_i**2
        +4.85*psi_i**3)/a_i]. Self descreening is excluded; full_engulfment
        optionally restores the complete-shell contribution specified above.
        These expressions follow the specifically audited OpenMM internal OBC2
        force; not every OpenMM GB example or historical GB model uses this integral.
        
        For f_ij=sqrt(r_ij**2+B_i*B_j*exp(-r_ij**2/(4*B_i*B_j))), the polar
        energy is -k_e/2 times the self and ordered cross sums q_i*q_j/f_ij,
        with dielectric factor (1/eps_in-exp(-kappa*f_ij)/eps_out). Self terms
        use f_ii=B_i exactly. The internal masked pair kernel is not used for self
        energy. This keeps every self once and each unordered pair once.
        
        A_eff=4*pi*sum_i (a_i+r_p)**2*(a_i/B_i)**6, in nm**2, and
        G_ACE=gamma*A_eff. The sixth-power factor is an empirical exposure proxy
        related to effective dielectric burial; it is not a geometric exposed-area
        fraction and is not clipped to [0,1]. Changes in coordinates can alter
        B_i and the ACE energy; changes in sigma can do this only in sigma mode. No additional protein occlusion is included.
        
        Autograd gives conservative derivatives of these scalar expressions within
        each smooth branch. max/abs, the descreening-region selection, and minimum
        images are piecewise, so global smoothness is not claimed. At switching
        surfaces derivatives require care. Finite overlap energies are a numerical
        property, not a validation of ghost chemistry or hydration accuracy.
        """
        torch._assert(positions_nm.dim() == 2 and positions_nm.size(0) == self.n_ghosts
                      and positions_nm.size(1) == 3, "positions must have shape (n_ghosts,3)")
        torch._assert(charges_e.dim() == 1 and charges_e.size(0) == self.n_ghosts,
                      "charges must have shape (n_ghosts,)")
        torch._assert(sigma_nm.dim() == 1 and sigma_nm.size(0) == self.n_ghosts,
                      "sigma must have shape (n_ghosts,)")
        x = positions_nm.to(dtype=torch.float64)
        q = charges_e.to(dtype=torch.float64)
        radius = self.cavity_radii(sigma_nm.to(dtype=torch.float64))
        torch._assert(torch.all(radius > self.obc_offset_nm),
                      "Every mapped cavity radius must exceed the positive OBC offset.")
        offset_radius = radius - self.obc_offset_nm
        scaled_radius = self.screening_scale * offset_radius
        delta = x[:, None, :] - x[None, :, :]
        delta = delta - self.box_nm * torch.round(delta / self.box_nm)
        r2 = torch.sum(delta * delta, dim=2)
        # Numerical regularization only: r_eff=sqrt(r_MI^2+delta^2), in nm.
        # This preserves sigma/coordinate gradients; it does not calibrate overlap physics.
        r = torch.sqrt(r2 + self.distance_softening_nm ** 2)
        sr_j = scaled_radius[None, :]
        or_i = offset_radius[:, None]
        upper = r + sr_j
        lower = torch.maximum(or_i, torch.abs(r - sr_j))
        integral = 0.5 * (
            1.0 / lower - 1.0 / upper
            + 0.25 * (r - sr_j * sr_j / r)
            * (1.0 / (upper * upper) - 1.0 / (lower * lower))
            + 0.5 * torch.log(lower / upper) / r
        )
        # Region for the partial-shell part. The optional complete-shell term follows.
        # The boolean region and max/abs branches are piecewise, not globally smooth.
        # Self DESCREENING is excluded; polar self ENERGY is retained below.
        integral = torch.where(r + sr_j >= or_i, integral, torch.zeros_like(integral))
        if self.full_engulfment:
            integral = integral + torch.where(sr_j - r > or_i, 1.0 / or_i - 1.0 / lower, torch.zeros_like(integral))
        integral = integral * self.off_diagonal
        # psi is dimensionless. OBCII polynomial coefficients (1,0.8,4.85)
        # are distinct from DESIGN alpha and the descreening screening_scale.
        psi = offset_radius * torch.sum(integral, dim=1)
        born = 1.0 / (
            1.0 / offset_radius
            - torch.tanh(psi - 0.8 * psi * psi + 4.85 * psi * psi * psi) / radius
        )
        # Every self term appears once. Ordered off-diagonal terms carry 1/2.
        self_screen = 1.0 / self.solute_dielectric - torch.exp(
            -self.kappa_nm_inv * born) / self.solvent_dielectric
        self_energy = -0.5 * self.coulomb_kj_mol_nm * torch.sum(
            self_screen * q * q / born)
        product = born[:, None] * born[None, :]
        kernel = torch.sqrt(r * r + product * torch.exp(-r * r / (4.0 * product)))
        pair_screen = 1.0 / self.solute_dielectric - torch.exp(
            -self.kappa_nm_inv * kernel) / self.solvent_dielectric
        pair_energy = -0.5 * self.coulomb_kj_mol_nm * torch.sum(
            self.off_diagonal * pair_screen * q[:, None] * q[None, :] / kernel)
        polar = self_energy + pair_energy
        # OpenMM ACE effective area, NOT sampled SASA: A_eff=4*pi*sum
        # (cavity+probe)^2*(cavity/Born)^6. gamma has kJ/mol/nm^2 units.
        nonpolar = (4.0 * math.pi * self.surface_coefficient_kj_mol_nm2) * torch.sum(
            (radius + self.probe_radius_nm) ** 2 * (radius / born) ** 6)
        return polar, nonpolar, born, radius

    @torch.jit.export
    def forward_scale(self, positions_angstrom: Tensor, signals: Tensor,
                      batch: Tensor, tim: Tensor) -> Tensor:
        """Return the negative aqueous-reference scalar for mlforce_ft.
        
        Parameters
        ----------
        positions_angstrom : torch.Tensor, shape (n_ghosts, 3)
            Ghost coordinates in angstrom, converted internally to nm by factor 0.1.
        signals : torch.Tensor, shape (n_ghosts, 3)
            Columns in plugin order [charge_e, epsilon_kJ_per_mol, sigma_nm]. Charges
            and sigma enter energy_components. Epsilon has an explicit zero-valued
            gradient path, since this baseline has no dispersion-depth dependence.
        batch : torch.Tensor
            Plugin batching label tensor; accepted for ABI compatibility and ignored.
            One fixed candidate, rather than multiple independent batches, is used.
        tim : torch.Tensor
            Plugin time tensor; accepted for ABI compatibility and ignored. There is
            no time-dependent or learned-force ramp inside the reference model.
        
        Returns
        -------
        correction : torch.Tensor, scalar
            Vcorr=-alpha*(G_GB+G_ACE), in kJ/mol, cast to positions_angstrom.dtype.
            Interior float64 arithmetic and gradients remain attached to inputs.
        
        Notes
        -----
        A favorable negative hydration estimate gives a positive design-reference
        penalty. This is hydration-only conditional normalization, not subtraction
        of the full conformational aqueous free energy. It does not demonstrate
        binding affinity, kinetics, containment, or correction efficacy.
        Forces are -dV/dx; attribute forces are -dV/dtheta. Gradients with respect
        to angstrom positions have kJ/mol/angstrom units and must be converted to
        OpenMM's kJ/mol/nm convention by the plugin. Do not apply the learned-force
        energy scale a second time. The adapter separately passes the driver's
        configured attribute weights to the plugin. These multiply attribute
        derivatives outside this scalar and do not change its energy.
        """
        torch._assert(signals.dim() == 2 and signals.size(0) == self.n_ghosts
                      and signals.size(1) == 3, "signals must be [q,epsilon,sigma]")
        polar, nonpolar, _, _ = self.energy_components(
            positions_angstrom * 0.1, signals[:, 0], signals[:, 2])
        # Keep an explicit zero epsilon path for plugins requesting all gradients.
        zero_epsilon = 0.0 * signals[:, 1].to(dtype=torch.float64).sum()
        correction = -self.alpha * (polar + nonpolar) + zero_epsilon
        # Match the plugin's input precision at the scalar boundary while
        # retaining stable float64 arithmetic and autograd inside the model.
        return correction.to(dtype=positions_angstrom.dtype)

    def forward(self, positions_angstrom: Tensor, signals: Tensor,
                batch: Tensor, tim: Tensor) -> Tensor:
        """Expose the same plugin-compatible scalar through nn.Module.forward.
        
        Parameters
        ----------
        positions_angstrom : torch.Tensor, shape (n_ghosts, 3)
            Ghost positions in angstrom, in the same fixed ordering as signals.
        signals : torch.Tensor, shape (n_ghosts, 3)
            [charge_e, epsilon_kJ_per_mol, sigma_nm] attribute columns.
        batch : torch.Tensor
            Accepted plugin batch labels; ignored for this single-candidate model.
        tim : torch.Tensor
            Accepted plugin time tensor; ignored by the stationary reference.
        
        Returns
        -------
        correction : torch.Tensor, scalar
            The forward_scale result in kJ/mol and positions_angstrom.dtype.
            Calling either method computes the same energy and gradient graph.
        """
        return self.forward_scale(positions_angstrom, signals, batch, tim)
