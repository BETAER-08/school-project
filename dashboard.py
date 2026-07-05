import socket
import json
import threading
import collections
import math
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

UDP_IP   = "0.0.0.0"
UDP_PORT = 5005
BUF_SIZE = 65535
HISTORY  = 800

GYRO_COLORS = [
    "#00ff61", "#ff7300", "#4db3ff", "#e633a0"
]
GYRO_LABELS = ["Gyro 1", "Gyro 2", "Gyro 3", "Gyro 4"]

class RingBuffer:
    def __init__(self, maxlen):
        self._buf = collections.deque(maxlen=maxlen)
    def append(self, v):
        self._buf.append(v)
    def get(self):
        return list(self._buf)

class TelemetryStore:
    def __init__(self):
        self.lock      = threading.Lock()
        self.t         = RingBuffer(HISTORY)
        self.spin      = RingBuffer(HISTORY)
        self.r_isco    = RingBuffer(HISTORY)
        self.h2_err    = RingBuffer(HISTORY)
        self.energy_err= RingBuffer(HISTORY)
        self.ortho_err = RingBuffer(HISTORY)
        self.gyros     = {
            i: {
                "omega":      RingBuffer(HISTORY),
                "phi":        RingBuffer(HISTORY),
                "cone":       RingBuffer(HISTORY),
                "axis_x":     RingBuffer(HISTORY),
                "axis_y":     RingBuffer(HISTORY),
                "axis_z":     RingBuffer(HISTORY),
                "pos_r":      RingBuffer(HISTORY),
                "active":     True,
            }
            for i in range(4)
        }
        self.latest = None

    def ingest(self, pkt: dict):
        with self.lock:
            self.t.append(pkt["t"])
            self.spin.append(pkt["spin"])
            self.r_isco.append(pkt["r_isco"])
            self.h2_err.append(pkt["h2_err"])
            self.energy_err.append(pkt["energy_err"])
            self.ortho_err.append(pkt["ortho_err"])
            for g in pkt["gyros"]:
                gi = g["id"]
                gd = self.gyros[gi]
                gd["omega"].append(g["omega"])
                gd["phi"].append(g["phi"])
                gd["cone"].append(g["cone"])
                gd["axis_x"].append(g["axis"][0])
                gd["axis_y"].append(g["axis"][1])
                gd["axis_z"].append(g["axis"][2])
                pos = g["pos"]
                gd["pos_r"].append(math.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2))
                gd["active"] = g["active"]
            self.latest = pkt

    def snapshot(self):
        with self.lock:
            t   = self.t.get()
            spin= self.spin.get()
            isco= self.r_isco.get()
            h2  = self.h2_err.get()
            ene = self.energy_err.get()
            ort = self.ortho_err.get()
            gyros = {}
            for i in range(4):
                gd = self.gyros[i]
                gyros[i] = {
                    "omega":  gd["omega"].get(),
                    "phi":    gd["phi"].get(),
                    "cone":   gd["cone"].get(),
                    "axis_x": gd["axis_x"].get(),
                    "axis_y": gd["axis_y"].get(),
                    "axis_z": gd["axis_z"].get(),
                    "pos_r":  gd["pos_r"].get(),
                    "active": gd["active"],
                }
            latest = self.latest
        return t, spin, isco, h2, ene, ort, gyros, latest


store = TelemetryStore()


def udp_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    sock.settimeout(0.5)
    print(f"[UDP] Listening on {UDP_IP}:{UDP_PORT}")
    while True:
        try:
            data, _ = sock.recvfrom(BUF_SIZE)
            pkt = json.loads(data.decode("utf-8"))
            store.ingest(pkt)
        except socket.timeout:
            continue
        except Exception as e:
            print(f"[UDP] parse error: {e}")


def build_dashboard():
    plt.rcParams.update({
        "figure.facecolor":  "#0a0a0f",
        "axes.facecolor":    "#0d0d18",
        "axes.edgecolor":    "#2a2a4a",
        "axes.labelcolor":   "#c0b080",
        "axes.titlecolor":   "#e0c060",
        "axes.titlesize":    9,
        "axes.labelsize":    8,
        "xtick.color":       "#7070a0",
        "ytick.color":       "#7070a0",
        "xtick.labelsize":   7,
        "ytick.labelsize":   7,
        "grid.color":        "#1e1e30",
        "grid.linestyle":    "--",
        "grid.linewidth":    0.5,
        "legend.fontsize":   7,
        "legend.facecolor":  "#0d0d18",
        "legend.edgecolor":  "#2a2a4a",
        "text.color":        "#c0b080",
        "lines.linewidth":   1.2,
    })

    fig = plt.figure(figsize=(22, 14), dpi=90)
    fig.patch.set_facecolor("#0a0a0f")
    fig.suptitle(
        "Kerr Black Hole — Lense-Thirring Gyroscope Telemetry Dashboard",
        fontsize=14, color="#ffd060", fontweight="bold", y=0.985,
    )

    gs = gridspec.GridSpec(
        4, 5,
        figure=fig,
        left=0.05, right=0.97,
        top=0.93,  bottom=0.06,
        hspace=0.62, wspace=0.40,
    )

    ax_omega    = fig.add_subplot(gs[0, 0:2])
    ax_phi      = fig.add_subplot(gs[0, 2:4])
    ax_cone     = fig.add_subplot(gs[1, 0:2])
    ax_axis_xyz = fig.add_subplot(gs[1, 2:4])
    ax_polar    = fig.add_subplot(gs[0:2, 4], projection="polar")
    ax_err      = fig.add_subplot(gs[2, 0:2])
    ax_spin     = fig.add_subplot(gs[2, 2])
    ax_posr     = fig.add_subplot(gs[2, 3])
    ax_omega_r  = fig.add_subplot(gs[2, 4])
    ax_phase_01 = fig.add_subplot(gs[3, 0])
    ax_phase_02 = fig.add_subplot(gs[3, 1])
    ax_phase_12 = fig.add_subplot(gs[3, 2])
    ax_cone_cmp = fig.add_subplot(gs[3, 3])
    ax_status   = fig.add_subplot(gs[3, 4])

    axes = [
        ax_omega, ax_phi, ax_cone, ax_axis_xyz,
        ax_polar, ax_err, ax_spin, ax_posr,
        ax_omega_r, ax_phase_01, ax_phase_02,
        ax_phase_12, ax_cone_cmp, ax_status,
    ]
    for ax in axes:
        if not hasattr(ax, "get_rlabel_position"):
            ax.grid(True)

    return fig, (
        ax_omega, ax_phi, ax_cone, ax_axis_xyz,
        ax_polar, ax_err, ax_spin, ax_posr,
        ax_omega_r, ax_phase_01, ax_phase_02,
        ax_phase_12, ax_cone_cmp, ax_status,
    )


def redraw(fig, axes, frame_count):
    (ax_omega, ax_phi, ax_cone, ax_axis_xyz,
     ax_polar, ax_err, ax_spin, ax_posr,
     ax_omega_r, ax_phase_01, ax_phase_02,
     ax_phase_12, ax_cone_cmp, ax_status) = axes

    t, spin, isco, h2, ene, ort, gyros, latest = store.snapshot()

    for ax in axes:
        if ax != ax_status:
            ax.cla()
            if not hasattr(ax, "get_rlabel_position"):
                ax.grid(True)

    if not t:
        for ax in axes:
            ax.set_facecolor("#0d0d18")
        fig.canvas.draw_idle()
        return

    T = np.array(t)

    ax_omega.set_title("Lense-Thirring Ω_LT  [rad/s]")
    ax_omega.set_xlabel("sim time [s]")
    for i in range(4):
        omega = gyros[i]["omega"]
        if len(omega) == len(T) and gyros[i]["active"]:
            ax_omega.plot(T, omega, color=GYRO_COLORS[i],
                          label=GYRO_LABELS[i], alpha=0.9)
    ax_omega.legend(loc="upper right")

    ax_phi.set_title("Precession Angle φ  [deg]")
    ax_phi.set_xlabel("sim time [s]")
    for i in range(4):
        phi = gyros[i]["phi"]
        if len(phi) == len(T) and gyros[i]["active"]:
            ax_phi.plot(T, phi, color=GYRO_COLORS[i],
                        label=GYRO_LABELS[i], alpha=0.9)
    ax_phi.legend(loc="upper right")

    ax_cone.set_title("Cone Angle θ  [rad]")
    ax_cone.set_xlabel("sim time [s]")
    for i in range(4):
        cone = gyros[i]["cone"]
        if len(cone) == len(T) and gyros[i]["active"]:
            ax_cone.plot(T, cone, color=GYRO_COLORS[i],
                         label=GYRO_LABELS[i], alpha=0.9)
    ax_cone.legend(loc="upper right")

    ax_axis_xyz.set_title("Gyro 1 — Spin Axis Components")
    ax_axis_xyz.set_xlabel("sim time [s]")
    if len(gyros[0]["axis_x"]) == len(T):
        ax_axis_xyz.plot(T, gyros[0]["axis_x"], color="#ff4444", label="Sx", alpha=0.9)
        ax_axis_xyz.plot(T, gyros[0]["axis_y"], color="#44ff44", label="Sy", alpha=0.9)
        ax_axis_xyz.plot(T, gyros[0]["axis_z"], color="#4488ff", label="Sz", alpha=0.9)
    ax_axis_xyz.axhline(0, color="#444466", linewidth=0.8)
    ax_axis_xyz.legend(loc="upper right")

    ax_polar.set_title("Spin Axis Polar Trace\n(active gyros)", pad=14)
    ax_polar.set_facecolor("#0d0d18")
    ax_polar.grid(color="#1e1e30", linestyle="--", linewidth=0.5)
    for i in range(4):
        ax_v = gyros[i]["axis_x"]
        ay_v = gyros[i]["axis_y"]
        if len(ax_v) >= 2 and gyros[i]["active"]:
            theta = np.arctan2(np.array(ay_v), np.array(ax_v))
            r_val = np.sqrt(np.array(ax_v)**2 + np.array(ay_v)**2)
            ax_polar.plot(theta, r_val, color=GYRO_COLORS[i],
                          alpha=0.7, linewidth=1.0, label=GYRO_LABELS[i])
            if len(theta) > 0:
                ax_polar.plot(theta[-1], r_val[-1], "o",
                              color=GYRO_COLORS[i], markersize=5)
    ax_polar.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2)

    ax_err.set_title("Numerical Error Monitors")
    ax_err.set_xlabel("sim time [s]")
    if len(h2) == len(T):
        ax_err.semilogy(T, np.array(h2) + 1e-20,  color="#ffd060", label="|h²| drift",     alpha=0.9)
    if len(ene) == len(T):
        ax_err.semilogy(T, np.array(ene) + 1e-20, color="#ff6060", label="||S|−1|",         alpha=0.9)
    if len(ort) == len(T):
        ax_err.semilogy(T, np.array(ort) + 1e-20, color="#60d0ff", label="|S·U| ortho err", alpha=0.9)
    ax_err.legend(loc="upper right")

    ax_spin.set_title("Black Hole Spin  a/M")
    ax_spin.set_xlabel("sim time [s]")
    if len(spin) == len(T):
        ax_spin.plot(T, spin, color="#ff8844", alpha=0.9)
        ax_spin.set_ylim(0, 1.05)
        ax_spin.axhline(spin[-1] if spin else 0,
                        color="#ffaa66", linewidth=0.6, linestyle=":")
        ax_spin.fill_between(T, spin, alpha=0.12, color="#ff8844")

    ax_posr.set_title("Gyro Orbital Radius  r/rs")
    ax_posr.set_xlabel("sim time [s]")
    for i in range(4):
        pr = gyros[i]["pos_r"]
        if len(pr) == len(T) and gyros[i]["active"]:
            ax_posr.plot(T, pr, color=GYRO_COLORS[i],
                         label=GYRO_LABELS[i], alpha=0.9)
    if len(isco) == len(T):
        ax_posr.fill_between(T, 0, isco,
                             color="#ff3333", alpha=0.08, label="ISCO")
    ax_posr.legend(loc="upper right")

    ax_omega_r.set_title("Ω_LT vs Radius  (r/rs)")
    ax_omega_r.set_xlabel("r / rs")
    ax_omega_r.set_ylabel("Ω_LT [rad/s]")
    for i in range(4):
        pr    = gyros[i]["pos_r"]
        omega = gyros[i]["omega"]
        n = min(len(pr), len(omega))
        if n > 0 and gyros[i]["active"]:
            ax_omega_r.scatter(pr[:n], omega[:n],
                               color=GYRO_COLORS[i], s=1.5,
                               alpha=0.4, label=GYRO_LABELS[i])
    r_range = np.linspace(1.5, 12.0, 300)
    if spin:
        rs_val = 1.0
        m_val = rs_val / 2.0
        j_val = spin[-1] * m_val
        sf_corr = np.clip(1.0 - 1.5 * rs_val / r_range, 0.0, None)
        omega_theory = j_val / r_range**3 * sf_corr
        ax_omega_r.plot(r_range, omega_theory,
                        color="#ffd060", linewidth=1.0,
                        linestyle="--", alpha=0.7, label="Kerr (strong-field)")
    ax_omega_r.legend(loc="upper right")
    ax_omega_r.set_yscale("log")

    def phase_plot(ax, i, j, label_i, label_j):
        cone_i = np.array(gyros[i]["cone"])
        cone_j = np.array(gyros[j]["cone"])
        n = min(len(cone_i), len(cone_j))
        ax.set_title(f"Phase Space: cone {label_i} vs {label_j}")
        ax.set_xlabel(f"cone {label_i} [rad]")
        ax.set_ylabel(f"cone {label_j} [rad]")
        if n < 2:
            return
        ci = cone_i[:n]
        cj = cone_j[:n]
        ax.scatter(ci, cj, c=np.linspace(0, 1, n),
                   cmap="plasma", s=2.0, alpha=0.6)
        ax.plot(ci[-1], cj[-1], "o", color="#ffffff", markersize=5)
        span_i = ci.max() - ci.min()
        span_j = cj.max() - cj.min()
        if span_i < 1e-4 and span_j < 1e-4:
            ax.text(0.5, 0.06,
                    "near-stationary\n(equatorial gyros)",
                    transform=ax.transAxes, ha="center",
                    fontsize=7, color="#807060", style="italic")
        pad_i = max(span_i * 0.25, 1e-3)
        pad_j = max(span_j * 0.25, 1e-3)
        ax.set_xlim(ci.min() - pad_i, ci.max() + pad_i)
        ax.set_ylim(cj.min() - pad_j, cj.max() + pad_j)

    phase_plot(ax_phase_01, 0, 1, "1", "2")
    phase_plot(ax_phase_02, 0, 2, "1", "3")
    phase_plot(ax_phase_12, 1, 2, "2", "3")

    ax_cone_cmp.set_title("Cone Angle Δ  (relative to Gyro 1)")
    ax_cone_cmp.set_xlabel("sim time [s]")
    ax_cone_cmp.set_ylabel("Δcone [rad]")
    base = np.array(gyros[0]["cone"])
    for i in range(1, 4):
        other = np.array(gyros[i]["cone"])
        n = min(len(base), len(other))
        if n > 0 and gyros[i]["active"]:
            ax_cone_cmp.plot(T[:n], other[:n] - base[:n],
                             color=GYRO_COLORS[i],
                             label=f"Δ({GYRO_LABELS[i]} − Gyro1)",
                             alpha=0.9)
    ax_cone_cmp.axhline(0, color="#444466", linewidth=0.8)
    ax_cone_cmp.legend(loc="upper right")

    ax_status.cla()
    ax_status.set_facecolor("#08080f")
    ax_status.axis("off")
    lines = ["─── LIVE STATUS ───"]
    if latest:
        lines += [
            f"  sim t   : {latest['t']:.2f} s",
            f"  spin a/M: {latest['spin']:.4f}",
            f"  r_ISCO  : {latest['r_isco']:.4f} rs",
            f"  h² err  : {latest['h2_err']:.2e}",
            f"  |S|−1   : {latest['energy_err']:.2e}",
            f"  S·U     : {latest['ortho_err']:.2e}",
            "",
            "─── GYROS ───",
        ]
        for g in latest["gyros"]:
            status = "ON " if g["active"] else "OFF"
            lines.append(
                f"  [{g['id']+1}] {status}  Ω={g['omega']:.3e}"
                f"  φ={g['phi']:.1f}°"
            )
    lines += [
        "",
        f"  samples : {len(T)}",
        f"  frame   : {frame_count}",
    ]
    for li, line in enumerate(lines):
        color = "#ffd060" if "STATUS" in line or "GYROS" in line else "#a0c0a0"
        ax_status.text(
            0.05, 0.97 - li * 0.052, line,
            transform=ax_status.transAxes,
            fontsize=7.5, color=color,
            fontfamily="monospace", va="top",
        )

    fig.canvas.draw_idle()


def main():
    listener = threading.Thread(target=udp_listener, daemon=True)
    listener.start()

    fig, axes = build_dashboard()
    frame_count = [0]

    def on_timer(event=None):
        frame_count[0] += 1
        redraw(fig, axes, frame_count[0])

    timer = fig.canvas.new_timer(interval=100)
    timer.add_callback(on_timer)
    timer.start()

    plt.show()


if __name__ == "__main__":
    main()