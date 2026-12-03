from phase_transitions import quantities as q
import numpy as np


def metropolis(lattice, n_x, n_y, J, B):
    # for each lattice site,
    # flip the spin, calculate the energy change
    # keep the flip if exp(-delta E/kT) > 1
    # if not, draw from U[0,1],
    # if exp(-delta E/kT) > random number, keep
    # else revert

    # f = {-4, -2, 0, 2, 4}

    for j in range(n_y):
        for i in range(n_x):
            lattice[j][i] = q.flip(lattice[j][i])
            f = q.neighbour_spin_sum(lattice, j, i)
            delta_E = q.energy_change(J, f, B, lattice[j][i])
            if np.exp(-delta_E) > 1:
                continue
            else:
                r = np.random.uniform(0, 1)
                if np.exp(-delta_E) > r:
                    continue
                else:
                    lattice[j][i] = q.flip(lattice[j][i])
    return lattice


def metropolis_n(n_x, n_y, n_sweeps, J, B):
    lattice = q.generate_lattice(n_x, n_y)
    for _ in range(n_sweeps):
        lattice = metropolis(lattice, n_x, n_y, J, B)
    return lattice

