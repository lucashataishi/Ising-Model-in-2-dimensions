import numpy as np
import matplotlib.pyplot as plt

def initialize_lattice(L=50,seed=None):
    rng = np.random.default_rng(seed)
    return rng.choice([-1,1], size=(L,L))

def total_energy(lattice):
    E = 0
    L = lattice.shape[0]
    for i in range(L):
        for j in range(L):
            s = lattice[i,j]
            E -= s* (
                lattice[(i+1) %L,j] +
                lattice[i,(j+1) %L]
            )
    return E

def magnetization(lattice):
    return np.sum(lattice)

#The Metropolis Algorithm

def metropolis_step(lattice, beta, rng):
    L = lattice.shape[0]
    i = rng.integers(0,L)
    j = rng.integers(0,L)

    s = lattice[i,j]
    neighbor_sum = (
        lattice[(i+1) %L, j] +
        lattice[(i-1) %L,j] +
        lattice[i, (j+1) %L] +
        lattice[i, (j-1) %L]
    )

    dE = 2 * s * neighbor_sum

    if dE < 0 or rng.random() < np.exp(-beta * dE):
        lattice[i,j] *= -1