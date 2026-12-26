from abc import ABC, abstractmethod
import numpy as np


class QuantumSystem(ABC):
    """Base interface for any 3D quantum wavefunction."""

    @abstractmethod
    def wavefunction(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Return complex wavefunction psi(x, y, z)."""
        pass

    @abstractmethod
    def default_bounds(self) -> float:
        """Return half-width L of the cubic sampling box [-L, L]^3."""
        pass

    def probability_density(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Return |psi(x, y, z)|^2."""
        psi = self.wavefunction(x, y, z)
        return np.abs(psi) ** 2

    def phase(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Return complex phase arg(psi) in [-pi, pi]."""
        psi = self.wavefunction(x, y, z)
        return np.angle(psi)
