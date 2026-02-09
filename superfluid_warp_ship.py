import numpy as np
import matplotlib.pyplot as plt

# -----------------------
# Grid and time settings
# -----------------------
Nx, Ny = 200, 200
dx = dy = 1.0

dt = 0.0005
num_steps = 20000   # long enough for engage, brief cruise, drop

# Times for warp envelope (faster TV-style)
t_on = 0.05         # warp turns on quickly
t_off = 0.6         # warp starts turning off

# -----------------------
# Physical parameters
# -----------------------
hbar = 1.0
m = 1.0

b0 = 0.0           # vacuum offset
q = 0.2            # softer log nonlinearity
rho_bar = 1.0      # reference density

# Warp bubble parameters (external potential)
x = np.arange(Nx) * dx
y = np.arange(Ny) * dy
X, Y = np.meshgrid(x, y, indexing="ij")
R2 = X**2 + Y**2

x_center = (Nx - 1) * dx / 2.0
y_center = (Ny - 1) * dy / 2.0
sigma = 15.0       # bubble size
V_amp = -1.0       # depth of warp potential

# Asymmetry strength: >0 means more compression in +x (front)
asym_strength = 0.3

# -----------------------
# Helpers
# -----------------------
def laplacian_z(z, dx, dy):
    """2D Laplacian with periodic boundaries."""
    return (
        (np.roll(z, 1, axis=0) - 2 * z + np.roll(z, -1, axis=0)) / dx**2 +
        (np.roll(z, 1, axis=1) - 2 * z + np.roll(z, -1, axis=1)) / dy**2
    )

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

def time_envelope(t):
    """
    Smooth on (0 -> t_on), hold (t_on -> t_off),
    smooth off (t_off -> T_total).
    """
    T_total = num_steps * dt

    # 0 -> 1 during turn-on
    u_on = t / t_on if t_on > 0 else 1.0
    # 0 -> 1 during turn-off
    if t <= t_off:
        u_off = 0.0
    else:
        u_off = (t - t_off) / (T_total - t_off)

    s_on = smoothstep(u_on)
    s_off = smoothstep(u_off)
    return s_on * (1.0 - s_off)

def V_ext(X, Y, t):
    """
    Warp-bubble-like external potential centered on grid,
    with front/back asymmetry along +x.
    """
    dx_c = X - x_center
    dy_c = Y - y_center
    r2_bubble = dx_c**2 + dy_c**2

    # Base symmetric Gaussian bubble
    base = V_amp * np.exp(-r2_bubble / (2.0 * sigma**2))

    # Asymmetric modulation: more compression in +x direction
    # tanh gives smooth front/back difference
    front_factor = 1.0 + asym_strength * np.tanh(dx_c / sigma)

    V_local = base * front_factor
    return time_envelope(t) * V_local

def F_log(Phi, R2):
    """
    Logarithmic nonlinearity:
    F(|Phi|^2) = b0 - q * ln( |Phi|^2 / rho_bar ).
    """
    rho = np.abs(Phi)**2 + 1e-16  # avoid log(0)
    return b0 - q * np.log(rho / rho_bar)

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

def compute_velocity(Phi):
    """
    Superfluid velocity from phase gradient:
    v = (hbar / m) * grad(S),  S = arg(Phi).
    """
    phase = np.angle(Phi)  # [-pi, pi]
    # Handle 2π jumps
    phase_xp = np.roll(phase, -1, axis=0)
    phase_xm = np.roll(phase, 1, axis=0)
    phase_yp = np.roll(phase, -1, axis=1)
    phase_ym = np.roll(phase, 1, axis=1)

    dSdx = np.angle(np.exp(1j * (phase_xp - phase_xm))) / (2.0 * dx)
    dSdy = np.angle(np.exp(1j * (phase_yp - phase_ym))) / (2.0 * dy)

    vx = (hbar / m) * dSdx
    vy = (hbar / m) * dSdy
    return vx, vy

# -----------------------
# Initial condition
# -----------------------
Phi = np.ones((Nx, Ny), dtype=np.complex128)
Phi += 0.0005 * (np.random.rand(Nx, Ny) + 1j * np.random.rand(Nx, Ny))

norm = np.sqrt(np.sum(np.abs(Phi)**2))
Phi /= norm / np.sqrt(Nx * Ny)

# Ship initial position (start at bubble center)
ship_x = x_center
ship_y = y_center

# -----------------------
# Visualization setup
# -----------------------
fig, ax = plt.subplots(figsize=(5, 5))
rho = np.abs(Phi)**2
im = ax.imshow(
    rho.T,
    origin="lower",
    cmap="magma",
    extent=[0, Nx * dx, 0, Ny * dy],
    interpolation="nearest",
)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("|Φ|²  t = 0.000")
plt.colorbar(im, ax=ax)

# Ship marker
ship_plot, = ax.plot([ship_x], [ship_y], marker='o',
                     color='cyan', markersize=6, label='ship')

ax.legend(loc='upper right')

plt.ion()
plt.tight_layout()
plt.show()

im.set_clim(0.95, 1.05)

# -----------------------
# Main evolution loop
# -----------------------
t = 0.0
plot_every = 5      # redraw more often for faster feel
ship_dt_factor = 0.5  # how strongly ship follows the flow

for n in range(num_steps):
    # evolve field
    Phi = step_Phi(Phi, t, dt)
    t += dt

    # compute flow and move ship
    vx, vy = compute_velocity(Phi)

    # bilinear sample velocity at ship position
    ix = int(ship_x / dx) % Nx
    iy = int(ship_y / dy) % Ny
    vxs = vx[ix, iy]
    vys = vy[ix, iy]

    ship_x += ship_dt_factor * vxs * dt
    ship_y += ship_dt_factor * vys * dt

    # keep ship inside box
    ship_x = np.mod(ship_x, Nx * dx)
    ship_y = np.mod(ship_y, Ny * dy)

    if n % plot_every == 0:
        rho = np.abs(Phi)**2
        im.set_data(rho.T)
        ship_plot.set_data([ship_x], [ship_y])
        ax.set_title(f"|Φ|²  t = {t:.3f}")
        plt.pause(0.0001)

plt.ioff()
plt.show()