from potentials import HydrogenicAtom, HarmonicOscillator3D, ParticleInBox3D
from sampler import sample_wavefunction
from visualizer import render_point_cloud


def main():
    # Switch between systems to test:
    system = HydrogenicAtom(n=3, l=2, m=0, z_eff=1.0)
    title = "Hydrogen Atom (n=3, l=2, m=0)"

    # system = HarmonicOscillator3D(nx=1, ny=0, nz=1)
    # title = "3D Quantum Harmonic Oscillator (1, 0, 1)"

    # system = ParticleInBox3D(nx=2, ny=1, nz=2)
    # title = "Particle in a 3D Box (2, 1, 2)"

    print(f"Sampling {title}...")
    x, y, z, probs, phases = sample_wavefunction(system, num_points=15000)

    print("Opening interactive 3D plot...")
    render_point_cloud(x, y, z, probs, phases, title=title, color_by="density")


if __name__ == "__main__":
    main()
