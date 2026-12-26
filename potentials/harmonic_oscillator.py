import numpy as np
from scipy.special import eval_hermite
from math import factorial
from .base import QuantumSystem


class HarmonicOscillator3D(QuantumSystem):
    def __init__(self, nx: int = 1, ny: int = 0, nz: int = 1, alpha: float = 1.0):
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.alpha = alpha  # sqrt(m * omega / hbar)

    def _psi_1d(self, n: int, coord: np.ndarray) -> np.ndarray:
        xi = self.alpha * coord
        norm = (self.alpha / np.sqrt(np.pi)) ** 0.5 / np.sqrt((2**n) * factorial(n))
        return norm * np.exp(-0.5 * xi**2) * eval_hermite(n, xi)

    def wavefunction(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (
            self._psi_1d(self.nx, x)
            * self._psi_1d(self.ny, y)
            * self._psi_1d(self.nz, z)
        ).astype(np.complex128)

    def default_bounds(self) -> float:
        n_max = max(self.nx, self.ny, self.nz)
        return (np.sqrt(2 * n_max + 1) + 2.5) / self.alpha
