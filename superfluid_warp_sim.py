import numpy as np
import matplotlib.pyplot as plt

# -----------------------
# Grid and time settings
# -----------------------
Nx, Ny = 200, 200
dx = dy = 1.0

dt = 0.0005         # small time step (explicit scheme)
num_steps = 5000    # total time steps

# -----------------------
# Physical parameters
# -----------------------
hbar = 1.0
m = 1.0

b0 = 0.0          # vacuum offset, tune as needed
q = 1.0           # strength of log nonlinearity
rho_bar = 1.0     # reference density

# Warp bubble parameters (external potential)
x = np.arange(Nx) * dx
y = np.arange(Ny) * dy
X, Y = np.meshgrid(x, y, indexing="ij")
R2 = X**2 + Y**2

x_center = Nx * dx / 2.0
y_center = Ny * dy / 2.0
sigma = 20.0      # bubble size
V_amp = -0.5      # depth/height of warp potential well

# Time envelope for switching warp on/off
t_on = 50 * dt
t_off = 4000 * dt


# -----------------------
# Helpers
# -----------------------
def laplacian_z(z, dx, dy):
    """2D Laplacian with periodic boundaries."""
    return (
        (np.roll(z, 1, axis=0) - 2 * z + np.roll(z, -1, axis=0)) / dx**2 +
        (np.roll(z, 1, axis=1) - 2 * z + np.roll(z, -1, axis=1)) / dy**2
    )


def time_envelope(t):
    """Smooth-ish on/off envelope for the warp bubble."""
    if t < t_on:
        return t / t_on
    elif t > t_off:
        return max(0.0, 1.0 - (t - t_off) / (num_steps * dt - t_off))
    else:
        return 1.0


def V_ext(X, Y, t):
    """Warp-bubble-like external potential centered on grid."""
    r2_bubble = (X - x_center)**2 + (Y - y_center)**2
    base = V_amp * np.exp(-r2_bubble / (2.0 * sigma**2))
    return time_envelope(t) * base


def F_log(Phi, R2):
    """
    Logarithmic nonlinearity:
    F(|Phi|^2) = b0 - q r^2 ln( |Phi|^2 / rho_bar ).
    """
    rho = np.abs(Phi)**2 + 1e-16  # avoid log(0)
    return b0 - q * R2 * np.log(rho / rho_bar)


def step_Phi(Phi, t, dt):
    """
    One explicit Euler time step for:
    i hbar d_t Phi =
      [ - (hbar^2 / 2m) ∇^2 + V_ext + F(|Phi|^2) ] Phi
    """
    lap_Phi = laplacian_z(Phi, dx, dy)
    kinetic = -(hbar**2 / (2.0 * m)) * lap_Phi

    V = V_ext(X, Y, t)
    F = F_log(Phi, R2)

    H_Phi = kinetic + (V + F) * Phi
    Phi_next = Phi - 1j * dt / hbar * H_Phi
    return Phi_next


# -----------------------
# Initial condition
# -----------------------
# Almost-uniform vacuum with tiny noise
Phi = np.ones((Nx, Ny), dtype=np.complex128)
Phi += 0.01 * (np.random.rand(Nx, Ny) + 1j * np.random.rand(Nx, Ny))

# Optionally normalize
norm = np.sqrt(np.sum(np.abs(Phi)**2))
Phi /= norm / np.sqrt(Nx * Ny)

# -----------------------
# Visualization setup
# -----------------------
fig, ax = plt.subplots(figsize=(5, 5))
rho = np.abs(Phi)**2
im = ax.imshow(rho.T, origin="lower", cmap="magma",
               extent=[0, Nx*dx, 0, Ny*dy])
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Super-vacuum superfluid density |Φ|²")
plt.colorbar(im, ax=ax)

plt.ion()
plt.tight_layout()
plt.show()

# -----------------------
# Main evolution loop
# -----------------------
t = 0.0
plot_every = 10  # update plot every N steps

for n in range(num_steps):
    Phi = step_Phi(Phi, t, dt)
    t += dt

    if n % plot_every == 0:
        rho = np.abs(Phi)**2
        im.set_data(rho.T)
        im.set_clim(vmin=rho.min(), vmax=rho.max())
        ax.set_title(f"|Φ|²  t = {t:.3f}")
        plt.pause(0.001)

plt.ioff()
plt.show()