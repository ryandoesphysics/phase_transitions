import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ---- white-on-transparent style ----------------------------------------------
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
        "font.size": 20,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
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
SPIN_CMAP = ListedColormap(["#3b6ea5", "#9fe0f0"])  # down = blue, up = pale cyan

# ---- core functions (same logic as your code) --------------------------------


def generate_lattice(n_x, n_y):
    return np.where(np.random.rand(n_y, n_x) < 0.5, -1.0, 1.0)


def neighbour_spin_sum(lattice, j, i):
    n_y, n_x = lattice.shape
    return (
        lattice[(j + 1) % n_y, i]
        + lattice[(j - 1) % n_y, i]
        + lattice[j, (i + 1) % n_x]
        + lattice[j, (i - 1) % n_x]
    )


def metropolis(lattice, J, B):
    """One sweep. Works on a copy, so the caller's lattice is never changed."""
    lattice = lattice.copy()
    n_y, n_x = lattice.shape
    for j in range(n_y):
        for i in range(n_x):
            lattice[j, i] *= -1
            f = neighbour_spin_sum(lattice, j, i)
            dE = -2 * (J * f + B) * lattice[j, i]
            if not (dE <= 0 or np.exp(-dE) > np.random.uniform(0, 1)):
                lattice[j, i] *= -1  # reject: flip back
    return lattice


def m_per_spin(lattice):
    return lattice.mean()


def run(lattice, J, B, n_sweeps, snapshot_at=()):
    """Evolve one lattice. Returns M after each sweep (index 0 = initial state)
    and a dict of lattice copies at the requested sweep numbers."""
    l = lattice.copy()
    M = [m_per_spin(l)]
    snaps = {0: l.copy()} if 0 in snapshot_at else {}
    for n in range(1, n_sweeps + 1):
        l = metropolis(l, J, B)
        M.append(m_per_spin(l))
        if n in snapshot_at:
            snaps[n] = l.copy()
    return np.array(M), snaps


def averaged_run(J, B, n_sweeps, n_runs=10, size=32):
    """Mean and std of M(sweep) over n_runs different random starting lattices."""
    all_M = np.array(
        [run(generate_lattice(size, size), J, B, n_sweeps)[0] for _ in range(n_runs)]
    )
    return all_M.mean(axis=0), all_M.std(axis=0)


# ---- the four individual figures ---------------------------------------------


def curve_figure(sweeps, mean, std, title):
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.plot(sweeps, mean, color="white")
    ax.fill_between(sweeps, mean - std, mean + std, color="white", alpha=0.25)
    ax.axhline(0, color="white", lw=0.8, ls="--", alpha=0.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(title)
    ax.set_xlabel("Number of sweeps")
    ax.set_ylabel("Magnetisation per spin")
    return fig


def snapshot_figure(snaps, title):
    n = len(snaps)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4), constrained_layout=True)
    for ax, (s, lat) in zip(np.atleast_1d(axes), snaps.items()):
        ax.imshow(lat, cmap=SPIN_CMAP, vmin=-1, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Sweep {s}")
        for spine in ax.spines.values():
            spine.set_color("white")
    fig.suptitle(title, fontsize=18, color="white")
    return fig


def make_all(n_sweeps=30, size=32, n_runs=10, snap_sweeps=(0, 3, 30)):
    start = generate_lattice(size, size)  # same starting lattice for both cases
    cases = [
        ("noint", "No interactions (J = 0, B = 0)", 0.0, 0.0),
        ("interact", "Interactions on (J = 0.5, B = -0.05)", 0.5, -0.05),
    ]
    sweeps = np.arange(0, n_sweeps + 1)
    for tag, title, J, B in cases:
        _, snaps = run(start, J, B, n_sweeps, snapshot_at=snap_sweeps)
        mean, std = averaged_run(J, B, n_sweeps, n_runs, size)

        fig1 = curve_figure(sweeps, mean, std, title)
        fig1.savefig(f"fig_{tag}_magnetisation.png", dpi=300)
        fig1.savefig(f"fig_{tag}_magnetisation.pdf")

        fig2 = snapshot_figure(snaps, title)
        fig2.savefig(f"fig_{tag}_snapshots.png", dpi=300)
        fig2.savefig(f"fig_{tag}_snapshots.pdf")


if __name__ == "__main__":
    make_all()
