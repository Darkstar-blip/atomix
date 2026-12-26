import numpy as np
from .base import QuantumSystem


class ParticleInBox3D(QuantumSystem):
    def __init__(self, nx: int = 2, ny: int = 1, nz: int = 2, length: float = 2.0):
        if min(nx, ny, nz) < 1:
            raise ValueError("Quantum numbers nx, ny, nz must be >= 1")
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.L = length

    def wavefunction(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        half = self.L / 2.0
        inside = (np.abs(x) <= half) & (np.abs(y) <= half) & (np.abs(z) <= half)
        norm = (2.0 / self.L) ** 1.5

        psi = (
            norm
            * np.sin(self.nx * np.pi * (x + half) / self.L)
            * np.sin(self.ny * np.pi * (y + half) / self.L)
            * np.sin(self.nz * np.pi * (z + half) / self.L)
        )
        return np.where(inside, psi, 0.0).astype(np.complex128)

    def default_bounds(self) -> float:
        return self.L / 2.0
