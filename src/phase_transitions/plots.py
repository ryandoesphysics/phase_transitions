from phase_transitions import metropolis as metro
from phase_transitions import quantities as q
from phase_transitions import analytical as ana
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "text.color": "white",
        "axes.labelcolor": "white",
        "axes.edgecolor": "white",
        "xtick.color": "white",
        "ytick.color": "white",
        "legend.facecolor": "none",
        "legend.edgecolor": "white",
        "font.size": 20,
        "lines.linewidth": 2.5,
    }
)

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams.update(
    {
        "text.usetex": False,  # no LaTeX needed
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],  # very close to Times
        "mathtext.fontset": "stix",  # math also looks like Times
    }
)

def milestone_plot():
    J = 0.5
    B = -0.05
    N_x = 32
    N_y = 32
    n_sweeps = 30
    lattice = q.generate_lattice(N_x, N_y)
    M_per_spin = [q.m_per_spin(lattice)]
    for _ in range(n_sweeps):
        lattice = metro.metropolis(lattice,n_x = N_x,n_y = N_y, J = J, B = B)
        M_per_spin.append(q.m_per_spin(lattice))

    plt.plot(np.arange(1, n_sweeps + 1), M_per_spin)
    plt.xlabel("Number of Sweeps")
    plt.ylabel("Magnetisation per Spin")
    plt.show()


def changingB_plot(J = 0.5, 
                   B = np.arange(-0.1, 0.11, 0.02), 
                   n_x = 32,
                   n_y = 32,
                   n_sweeps = 30):
    lattice = q.generate_lattice(n_x, n_y)
    for b in B:
        l = lattice.copy()
        M_per_spin = [q.m_per_spin(l)]
        for n in range(n_sweeps):
            l = q.metropolis(l, J, b)
            M_per_spin.append(q.m_per_spin(l))
        plt.plot(np.arange(0, n_sweeps + 1), M_per_spin, label=f"B = {b:.2f}")
    plt.xlabel("Number of Sweeps")
    plt.ylabel("Magnetisation per Spin")
    plt.legend()
    plt.show()


# Investigate the effect of varying the exchange force.
# Output magnetisation per spin with no external field applied for
# values of  0<=J/kT<=1.
# Compare to analytic prediction


def changingJ_plot(J: np.ndarray = np.linspace(0, 1, 11),
                   B: int = 0,
                   n_x: int = 32,
                   n_y: int = 32, 
                   n_sweeps: int = 30):
    lattice = q.generate_lattice(n_x, n_y)
    result = []
    for j in J:
        l = lattice.copy()
        M_per_spin = [q.m_per_spin(l)]
        for n in range(n_sweeps):
            l = metro.metropolis(l, j, B)
            M_per_spin.append(q.m_per_spin(l))
        result.append(M_per_spin)
    M_s_sim = [result[i][-1] for i in range(len(result))]
    M_s_analytical = ana.analytical_changing_J(J)
    plt.plot(J, M_s_sim, label="simulated result")
    plt.plot(J, M_s_analytical, label="analytical result")
    plt.legend()
    plt.show()
