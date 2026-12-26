import numpy as np
from scipy.special import genlaguerre, sph_harm
from math import factorial
from .base import QuantumSystem


class HydrogenicAtom(QuantumSystem):
    def __init__(self, n: int = 3, l: int = 2, m: int = 0, z_eff: float = 1.0, a0: float = 1.0):
        if n < 1:
            raise ValueError("n must be >= 1")
        if not (0 <= l < n):
            raise ValueError("l must satisfy 0 <= l < n")
        if not (-l <= m <= l):
            raise ValueError("m must satisfy -l <= m <= l")

        self.n = n
        self.l = l
        self.m = m
        self.z_eff = z_eff
        self.a0 = a0

    def energy_ev(self) -> float:
        """Quantized Bohr/Schrodinger energy level in eV."""
        return -13.6 * (self.z_eff ** 2) / (self.n ** 2)

    def radial_wavefunction(self, r: np.ndarray) -> np.ndarray:
        """Compute R_{n,l}(r)."""
        rho = 2.0 * self.z_eff * r / (self.n * self.a0)
        norm = np.sqrt(
            (2.0 * self.z_eff / (self.n * self.a0)) ** 3
            * factorial(self.n - self.l - 1)
            / (2.0 * self.n * factorial(self.n + self.l))
        )
        laguerre = genlaguerre(self.n - self.l - 1, 2 * self.l + 1)(rho)
        return norm * np.exp(-rho / 2.0) * (rho ** self.l) * laguerre

    def wavefunction(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        r = np.sqrt(x**2 + y**2 + z**2)
        r_safe = np.where(r == 0, 1e-12, r)
        theta = np.arccos(np.clip(z / r_safe, -1.0, 1.0))
        phi = np.arctan2(y, x)

        R = self.radial_wavefunction(r)
        Y = sph_harm(self.m, self.l, phi, theta)
        return R * Y

    def probability_current_phi(self, r: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Azimuthal phase-flow speed proportional to m / (r sin(theta))."""
        denom = np.maximum(r * np.sin(theta), 1e-6)
        return self.m / denom

    def sample_cdf(self, num_points: int = 15000, grid_size: int = 2000, seed: int = 42):
        """Exact separable CDF inverse sampling in spherical coordinates (r, theta, phi)."""
        rng = np.random.default_rng(seed)
        r_max = self.default_bounds()

        # 1. Radial CDF: P(r) ~ r^2 |R_{n,l}(r)|^2
        r_grid = np.linspace(0.0, r_max, grid_size)
        R = self.radial_wavefunction(r_grid)
        r_pdf = (r_grid ** 2) * (R ** 2)
        r_cdf = np.cumsum(r_pdf)
        r_cdf /= r_cdf[-1]
        r_samples = np.interp(rng.random(num_points), r_cdf, r_grid)

        # 2. Polar CDF: P(theta) ~ sin(theta) |Y_l^m(theta, 0)|^2
        theta_grid = np.linspace(0.0, np.pi, grid_size)
        Y_theta = sph_harm(self.m, self.l, 0.0, theta_grid)
        theta_pdf = np.sin(theta_grid) * (np.abs(Y_theta) ** 2)
        theta_cdf = np.cumsum(theta_pdf)
        theta_cdf /= theta_cdf[-1]
        theta_samples = np.interp(rng.random(num_points), theta_cdf, theta_grid)

        # 3. Azimuthal angle phi is uniform on [0, 2*pi)
        phi_samples = rng.uniform(0.0, 2.0 * np.pi, num_points)

        # Convert spherical -> Cartesian
        x = r_samples * np.sin(theta_samples) * np.cos(phi_samples)
        y = r_samples * np.sin(theta_samples) * np.sin(phi_samples)
        z = r_samples * np.cos(theta_samples)

        probs = self.probability_density(x, y, z)
        phases = self.phase(x, y, z)
        return x, y, z, probs, phases

    def default_bounds(self) -> float:
        return (2.5 * self.n**2 + 4.0) * (self.a0 / self.z_eff)
