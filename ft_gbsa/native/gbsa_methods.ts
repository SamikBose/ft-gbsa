# OBC2/ACE TorchScript methods compiled by LibTorch C++ Module.define.
# Equations and parameter provenance: ../model.py. No Python execution.
# Float64 arithmetic; forward_scale exposes float32-compatible autograd.

def cavity_radii(self, sigma_nm: Tensor) -> Tensor:
    if self.fixed_radius_mode:
        return 0.0 * sigma_nm + self.fixed_radius_nm
    return self.radius_sigma_scale * sigma_nm + self.radius_offset_nm

def energy_components(self, positions_nm: Tensor, charges_e: Tensor, sigma_nm: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    assert positions_nm.dim() == 2 and positions_nm.size(0) == self.n_ghosts and (positions_nm.size(1) == 3), 'positions must have shape (n_ghosts,3)'
    assert charges_e.dim() == 1 and charges_e.size(0) == self.n_ghosts, 'charges must have shape (n_ghosts,)'
    assert sigma_nm.dim() == 1 and sigma_nm.size(0) == self.n_ghosts, 'sigma must have shape (n_ghosts,)'
    x = positions_nm.double()
    q = charges_e.double()
    radius = self.cavity_radii(sigma_nm.double())
    assert torch.all(radius > self.obc_offset_nm), 'Every mapped cavity radius must exceed the positive OBC offset.'
    offset_radius = radius - self.obc_offset_nm
    scaled_radius = self.screening_scale * offset_radius
    delta = x[:, None, :] - x[None, :, :]
    delta = delta - self.box_nm * torch.round(delta / self.box_nm)
    r2 = torch.sum(delta * delta, dim=2)
    r = torch.sqrt(r2 + self.distance_softening_nm ** 2)
    sr_j = scaled_radius[None, :]
    or_i = offset_radius[:, None]
    upper = r + sr_j
    lower = torch.maximum(or_i, torch.abs(r - sr_j))
    integral = 0.5 * (1.0 / lower - 1.0 / upper + 0.25 * (r - sr_j * sr_j / r) * (1.0 / (upper * upper) - 1.0 / (lower * lower)) + 0.5 * torch.log(lower / upper) / r)
    integral = torch.where(r + sr_j >= or_i, integral, torch.zeros_like(integral))
    if self.full_engulfment:
        integral = integral + torch.where(sr_j - r > or_i, 1.0 / or_i - 1.0 / lower, torch.zeros_like(integral))
    integral = integral * self.off_diagonal
    psi = offset_radius * torch.sum(integral, dim=1)
    born = 1.0 / (1.0 / offset_radius - torch.tanh(psi - 0.8 * psi * psi + 4.85 * psi * psi * psi) / radius)
    self_screen = 1.0 / self.solute_dielectric - torch.exp(-self.kappa_nm_inv * born) / self.solvent_dielectric
    self_energy = -0.5 * self.coulomb_kj_mol_nm * torch.sum(self_screen * q * q / born)
    product = born[:, None] * born[None, :]
    kernel = torch.sqrt(r * r + product * torch.exp(-r * r / (4.0 * product)))
    pair_screen = 1.0 / self.solute_dielectric - torch.exp(-self.kappa_nm_inv * kernel) / self.solvent_dielectric
    pair_energy = -0.5 * self.coulomb_kj_mol_nm * torch.sum(self.off_diagonal * pair_screen * q[:, None] * q[None, :] / kernel)
    polar = self_energy + pair_energy
    nonpolar = 4.0 * 3.141592653589793 * self.surface_coefficient_kj_mol_nm2 * torch.sum((radius + self.probe_radius_nm) ** 2 * (radius / born) ** 6)
    return (polar, nonpolar, born, radius)

def forward_scale(self, positions_angstrom: Tensor, signals: Tensor, batch: Tensor, tim: Tensor) -> Tensor:
    assert signals.dim() == 2 and signals.size(0) == self.n_ghosts and (signals.size(1) == 3), 'signals must be [q,epsilon,sigma]'
    polar, nonpolar, _, _ = self.energy_components(positions_angstrom * 0.1, signals[:, 0], signals[:, 2])
    zero_epsilon = 0.0 * signals[:, 1].double().sum()
    correction = -self.alpha * (polar + nonpolar) + zero_epsilon
    return correction.to(dtype=positions_angstrom.dtype)

def forward(self, positions_angstrom: Tensor, signals: Tensor, batch: Tensor, tim: Tensor) -> Tensor:
    return self.forward_scale(positions_angstrom, signals, batch, tim)
