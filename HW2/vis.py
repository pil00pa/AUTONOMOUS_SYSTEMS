import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def plot_position_error(data: np.ndarray, dt: float, title: str = "Position Error") -> None:
    t = np.arange(len(data)) * dt
    error = data[:, 1] - data[:, 0]  # est - true
    lower, upper = data[:, 2], data[:, 3]

    plt.figure(figsize=(10, 4))
    plt.plot(t, error, label="Position error", color="tab:blue")
    plt.fill_between(t, lower, upper, color="tab:blue", alpha=0.2, label="±2σ band")
    plt.axhline(0, color="black", linestyle="--", linewidth=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("Position error (m)")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def save_particles_gif(
    theta_history: np.ndarray,
    weights_history: np.ndarray,
    true_theta: np.ndarray,
    dt: float,
    filename: str = "pendulum_pf.gif",
    theta_range: tuple[float, float] = (-1.0, 1.0),
    num_bins: int = 100,
    stride: int = 1,
    fps: int = 25,
) -> None:
    indices = np.arange(0, len(true_theta), stride)
    low, high = theta_range
    bins = np.linspace(low, high, num_bins + 1)

    fig, ax = plt.subplots(figsize=(9, 4))

    def draw_frame(frame_idx: int):
        ax.clear()
        t_val = frame_idx * dt
        thetas = theta_history[frame_idx]
        weights = weights_history[frame_idx]
        truth = true_theta[frame_idx]

        ax.hist(
            thetas,
            bins=bins,
            weights=weights,
            density=True,
            color="tab:blue",
            alpha=0.55,
            label="Particles",
        )
        ax.axvline(truth, color="tab:red", linestyle="-", linewidth=2.2, label="True theta")

        mean_theta = np.sum(weights * thetas)
        ax.axvline(mean_theta, color="tab:orange", linestyle="--", linewidth=1.8, label="Particle mean")

        ax.set_xlim(low, high)
        ax.set_ylim(0, 8.0)
        ax.set_xlabel(r"$\theta$ (rad)")
        ax.set_ylabel("Density")
        ax.set_title(f"t = {t_val:.2f} s")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    anim = FuncAnimation(fig, draw_frame, frames=indices, interval=1000 / fps)
    anim.save(filename, writer=PillowWriter(fps=fps))
    plt.close(fig)
