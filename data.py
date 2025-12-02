import numpy as np
import torch
import math
from tqdm import tqdm

def get_forcing(H):
    y = np.linspace(0, 2*np.pi, H, endpoint=False)
    forcing = -4 * np.cos(4 * y)
    forcing = forcing.reshape(1, H, 1)   # shape (1, H, 1)
    return forcing

def evolve_vorticity(w, forcing, dt, v):
    """
    w: (H, W)
    forcing: (1, H, 1)
    """
    # finite-difference laplacian for diffusion
    lap = (
        -4*w
        + np.roll(w, 1, axis=0)
        + np.roll(w, -1, axis=0)
        + np.roll(w, 1, axis=1)
        + np.roll(w, -1, axis=1)
    )

    # velocity field from stream function (very crude)
    psi = lap
    ux = np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)
    uy = -(np.roll(psi, -1, axis=0) - np.roll(psi, 1, axis=0))

    adv = ux * (np.roll(w, -1, axis=1) - np.roll(w, 1, axis=1)) + \
          uy * (np.roll(w, -1, axis=0) - np.roll(w, 1, axis=0))

    # NS vorticity update (synthetic)
    dw = -adv + v * lap + forcing.squeeze()

    return w + dt * dw

def generate_dataset(
    N=50, T=64, H=64, W=64,
    Re=500, dt=0.005,
    save_path="NS_synthetic_reordered.npy"
):
    v = 1.0 / Re
    forcing = get_forcing(H)

    data = np.zeros((N, T, H, W), dtype=np.float32)

    for n in tqdm(range(N)):
        # random initial vorticity
        w = np.random.randn(H, W).astype(np.float32) * 0.1
        data[n, 0] = w

        for t in range(1, T):
            w = evolve_vorticity(w, forcing, dt, v)
            data[n, t] = w

    np.save(save_path, data)
    print("Saved dataset:", save_path)
    print("Final shape:", data.shape)

generate_dataset(
    N=50,      # number of samples
    T=64,      # time steps
    H=64, W=64,
    Re=500,
    dt=0.01,
    save_path="data/NS_synthetic_reordered.npy"
)
