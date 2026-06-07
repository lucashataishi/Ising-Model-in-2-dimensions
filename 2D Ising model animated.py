import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def initialize_lattice(L, seed = None):
    rng = np.random.default_rng(seed)
    return rng.choice([-1,1], size = (L,L))

def metropolis_step(lattice,beta,rng):
    L = lattice.shape[0]
    i = rng.integers(0,L)
    j = rng.integers(0,L)

    s = lattice[i,j]
    neighbor_sum = (
        lattice[(i+1) %L, j] +
        lattice[(i-1) %L,j] +
        lattice[i,(j+1) %L] +
        lattice[i,(j-1) %L]
    )

    dE = 2 * s * neighbor_sum

    if dE <= 0 or rng.random() < np.exp(-beta * dE):
        lattice[i,j] *= -1

def animate_ising(L,T,sweeps, seed):
    rng = np.random.default_rng(seed)
    lattice = initialize_lattice(L,seed)
    beta = 1.0/T

    fig, ax = plt.subplots(figsize=(5,5))
    im = ax.imshow(lattice, cmap = "coolwarm", interpolation = "nearest", vmin = -1, vmax = 1)
    title = ax.set_title(f"2D Ising model, T = {T}")
    plt.colorbar(im, ax=ax, label="spin")

    def update(frame):
        for _ in range(sweeps):
            for _ in range(L * L):
                metropolis_step(lattice, beta, rng)

            im.set_data(lattice)
            title.set_text(f"2D Ising model, T={T}, sweep={frame + 1}")
            return im, title

    anim = FuncAnimation(fig,update, frames = sweeps, interval = 10, blit=False, repeat = False)
    plt.show()
    return anim

#Run

anim = animate_ising(L=40, T = 10.0, sweeps = 500, seed = 42)



# How to compute critical temperature numerically here?