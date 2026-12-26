import numpy as np
from potentials import QuantumSystem


def sample_wavefunction(
    system: QuantumSystem,
    num_points: int = 15000,
    batch_size: int = 100000,
    seed: int = 42,
):
    """Use exact CDF sampling when supported; otherwise use 3D rejection sampling."""
    if hasattr(system, "sample_cdf"):
        return system.sample_cdf(num_points=num_points, seed=seed)

    rng = np.random.default_rng(seed)
    L = system.default_bounds()

    probe = rng.uniform(-L, L, size=(3, 50000))
    max_prob = np.max(system.probability_density(probe[0], probe[1], probe[2]))
    if max_prob == 0:
        raise RuntimeError("Wavefunction density is zero across the sampling bounds.")
    max_prob *= 1.15

    xs, ys, zs, probs, phases = [], [], [], [], []
    collected = 0

    while collected < num_points:
        x = rng.uniform(-L, L, batch_size)
        y = rng.uniform(-L, L, batch_size)
        z = rng.uniform(-L, L, batch_size)

        p = system.probability_density(x, y, z)
        accept = rng.uniform(0.0, max_prob, batch_size) < p

        if np.any(accept):
            xs.append(x[accept])
            ys.append(y[accept])
            zs.append(z[accept])
            probs.append(p[accept])
            phases.append(system.phase(x[accept], y[accept], z[accept]))
            collected += int(np.sum(accept))

    return (
        np.concatenate(xs)[:num_points],
        np.concatenate(ys)[:num_points],
        np.concatenate(zs)[:num_points],
        np.concatenate(probs)[:num_points],
        np.concatenate(phases)[:num_points],
    )
