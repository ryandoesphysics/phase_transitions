import numpy as np
import matplotlib.pyplot as plt
# transition from paramagnetic material to ferromagnetic material
# or transition from solid to liquid

# generate n_x * n_y 2d array

def generate_lattice(n_x, n_y):
    lattice = np.random.rand(n_y, n_x)
    for j in range(n_y):
        for i in range(n_x):
            lattice[j][i] = -1 if lattice[j][i] < 0.5 else 1
    return lattice


def neighbour_spin_sum(lattice, j, i):
    n_y = len(lattice)
    n_x = len(lattice[0])
    n = (
        lattice[(j + 1) % n_y, i]
        + lattice[(j - 1) % n_y, i]
        + lattice[j, (i + 1) % n_x]
        + lattice[j, (i - 1) % n_x]
    )
    return n


def total_energy(lattice, B, J):
    n_x = len(lattice[0])
    n_y = len(lattice)

    spin_sum = 0
    neighbour_sum = 0

    for j in range(n_y):
        for i in range(n_x):
            current = lattice[j][i]
            spin_sum += current
            neighbour_sum += current * neighbour_spin_sum(lattice, j, i)

    return -B * spin_sum - J * neighbour_sum


def energy_change(J, f, B, s_alpha):
    return -2 * (J * f + B) * s_alpha


def flip(spin):
    spin = -1 if spin == 1 else 1
    return spin


def m_per_spin(lattice):
    n_x = len(lattice[0])
    n_y = len(lattice)
    s_alpha = 0
    for j in range(n_y):
        s_alpha += sum(lattice[j])
    return s_alpha / (n_x * n_y)




