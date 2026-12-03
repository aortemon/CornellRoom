import matplotlib.pyplot as plt
import numpy as np

resolutions = ["640×360", "960×540", "1280×720", "1366×768", "1600×900", "1920×1080"]
fps_no_optix = [60.0, 60.0, 60.0, 60.0, 53.8, 43.0]
fps_optix = [60.0, 46.2, 27.6, 23.4, 16.9, 13.3]

x = np.arange(len(resolutions))

fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)

ax.plot(x, fps_no_optix, marker="o", linewidth=2.5, markersize=8, color="#1f77b4", label="Without OptiX (OptiX: OFF)")
ax.plot(x, fps_optix, marker="s", linewidth=2.5, markersize=8, color="#2ca02c", label="With OptiX (OptiX: ON)")
ax.axhline(60.0, color="#d62728", linestyle="--", linewidth=1.2, label="X11 VSync Limit (60 FPS)")

for i in range(len(x)):
    ax.annotate(f"{fps_no_optix[i]:.1f}", (x[i], fps_no_optix[i]), textcoords="offset points", xytext=(0, 8), ha="center", color="#1f77b4", fontweight="bold")
    offset_y = -15 if i == 0 else 8
    ax.annotate(f"{fps_optix[i]:.1f}", (x[i], fps_optix[i]), textcoords="offset points", xytext=(0, offset_y), ha="center", color="#2ca02c", fontweight="bold")

ax.set_title("FPS vs. Screen Resolution (OptiX OFF vs. OptiX ON)", fontsize=12, fontweight="bold")
ax.set_xlabel("Screen Resolution")
ax.set_ylabel("Frames Per Second (FPS)")
ax.set_xticks(x)
ax.set_xticklabels(resolutions)
ax.set_ylim(0, 72)
ax.grid(True, alpha=0.3)
ax.legend(loc="lower left")

fig.tight_layout()
fig.savefig("docs/diagrams/fps_vs_resolution_combined.png")
plt.close(fig)
