"""S-curve tracking demo.

Run: python example.py
Writes stanley_scurve.mp4 (requires matplotlib + ffmpeg).
Falls back to stanley_scurve.png without ffmpeg, stats only without matplotlib.
"""

import shutil
import numpy as np
from stanley_controller import StanleyController

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Circle
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

CTRL_DT = 0.25
PHYS_DT = 0.05
MAX_T = 40.0
ROBOT_R = 0.3
TITLE = 'Stanley + PID controller — S-curve demo'
VIDEO_OUT = 'stanley_scurve.mp4'
PNG_OUT = 'stanley_scurve.png'


def make_scurve(ds=0.25):
    x = np.linspace(0.0, 8.0, 4001)
    y = 1.5 * np.sin(np.pi * x / 4.0)
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_wp = np.arange(0.0, s[-1], ds)
    xw = np.interp(s_wp, s, x)
    yw = np.interp(s_wp, s, y)
    h = np.arctan2(np.gradient(yw), np.gradient(xw))
    traj = np.column_stack([xw, yw, np.cos(h), np.sin(h)])
    dense = np.column_stack([x, y])
    dense_h = np.arctan2(np.gradient(y), np.gradient(x))
    return traj, dense, dense_h


def signed_cte(px, py, dense, dense_h):
    i = int(np.argmin((dense[:, 0] - px)**2 + (dense[:, 1] - py)**2))
    ex, ey = px - dense[i, 0], py - dense[i, 1]
    return np.sin(dense_h[i]) * ex - np.cos(dense_h[i]) * ey


def simulate(ctrl, traj, dense, dense_h):
    px, py = traj[0, 0], traj[0, 1]
    th = np.arctan2(traj[0, 3], traj[0, 2])
    ctrl.set_trajectory(traj)
    steps_per = int(round(CTRL_DT / PHYS_DT))
    v = w = 0.0
    mode = 'stop'
    log = []
    t = 0.0
    k = 0
    while t < MAX_T:
        if k % steps_per == 0:
            v, w = ctrl.compute(px, py, th)
            mode = ctrl.last_mode
            if ctrl.is_done(px, py):
                break
        px += v * np.cos(th) * PHYS_DT
        py += v * np.sin(th) * PHYS_DT
        th = np.arctan2(np.sin(th + w * PHYS_DT), np.cos(th + w * PHYS_DT))
        log.append((t, px, py, th, v, w,
                    signed_cte(px, py, dense, dense_h), mode))
        t += PHYS_DT
        k += 1
    return log


def make_figure(dense, traj, cte_a, t_end):
    fig = plt.figure(figsize=(12, 6.8), dpi=100)
    ax = fig.add_axes([0.06, 0.32, 0.90, 0.62])
    axe = fig.add_axes([0.06, 0.07, 0.90, 0.18])

    ax.plot(dense[:, 0], dense[:, 1], '--', color='gray', lw=1.5,
            label='reference S-curve')
    ax.plot(traj[:, 0], traj[:, 1], '.', color='lightgray', ms=3)
    ax.set_xlim(-0.8, 8.8)
    ax.set_ylim(-2.4, 2.4)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.set_title(TITLE, fontsize=13)

    cmax = max(0.4, np.max(np.abs(cte_a)) * 1.15)
    axe.axhline(0, color='gray', lw=0.8)
    axe.set_xlim(0, t_end + 0.5)
    axe.set_ylim(-cmax, cmax)
    axe.set_ylabel('cross-track [m]')
    axe.set_xlabel('time [s]')
    axe.grid(alpha=0.3)
    return fig, ax, axe


def render_video(log, traj, dense, out_path):
    t_a = np.array([r[0] for r in log])
    px_a = np.array([r[1] for r in log])
    py_a = np.array([r[2] for r in log])
    th_a = np.array([r[3] for r in log])
    v_a = np.array([r[4] for r in log])
    w_a = np.array([r[5] for r in log])
    cte_a = np.array([r[6] for r in log])
    modes = [r[7] for r in log]

    fig, ax, axe = make_figure(dense, traj, cte_a, t_a[-1])
    trail, = ax.plot([], [], '-', color='royalblue', lw=2, label='robot')
    body = Circle((px_a[0], py_a[0]), ROBOT_R, fc='none', ec='royalblue', lw=2)
    ax.add_patch(body)
    heading, = ax.plot([], [], '-', color='black', lw=2)
    info = ax.text(0.02, 0.97, '', transform=ax.transAxes, va='top', ha='left',
                   fontsize=10, family='monospace',
                   bbox=dict(fc='white', alpha=0.8, ec='none'))
    ax.legend(loc='lower right', fontsize=9)
    cte_line, = axe.plot([], [], '-', color='royalblue', lw=1.5)

    writer = FFMpegWriter(fps=int(round(1.0 / PHYS_DT)), bitrate=2400)
    with writer.saving(fig, out_path, dpi=100):
        for i in range(len(log)):
            trail.set_data(px_a[:i + 1], py_a[:i + 1])
            body.center = (px_a[i], py_a[i])
            heading.set_data(
                [px_a[i], px_a[i] + ROBOT_R * 1.6 * np.cos(th_a[i])],
                [py_a[i], py_a[i] + ROBOT_R * 1.6 * np.sin(th_a[i])])
            info.set_text(
                f't={t_a[i]:5.2f}s  mode={modes[i]:<7s}\n'
                f'v={v_a[i]:+.2f} m/s  w={w_a[i]:+.2f} rad/s\n'
                f'cte={cte_a[i]:+.3f} m  '
                f'max|cte|={np.max(np.abs(cte_a[:i + 1])):.3f} m')
            cte_line.set_data(t_a[:i + 1], cte_a[:i + 1])
            writer.grab_frame()
    plt.close(fig)


def render_png(log, traj, dense, out_path):
    t_a = np.array([r[0] for r in log])
    px_a = np.array([r[1] for r in log])
    py_a = np.array([r[2] for r in log])
    cte_a = np.array([r[6] for r in log])

    fig, ax, axe = make_figure(dense, traj, cte_a, t_a[-1])
    ax.plot(px_a, py_a, '-', color='royalblue', lw=2, label='robot')
    ax.legend(loc='lower right', fontsize=9)
    axe.plot(t_a, cte_a, '-', color='royalblue', lw=1.5)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    traj, dense, dense_h = make_scurve()
    ctrl = StanleyController(time_step=CTRL_DT)
    log = simulate(ctrl, traj, dense, dense_h)

    cte = np.array([r[6] for r in log])
    print(f'finished in {log[-1][0]:.2f}s  '
          f'max|cte|={np.max(np.abs(cte)):.3f} m  '
          f'mean|cte|={np.mean(np.abs(cte)):.3f} m')

    if not HAS_MPL:
        print('matplotlib not installed -> stats only')
        return
    if shutil.which('ffmpeg'):
        render_video(log, traj, dense, VIDEO_OUT)
        print(f'video saved to {VIDEO_OUT}')
    else:
        render_png(log, traj, dense, PNG_OUT)
        print(f'ffmpeg not found -> static plot saved to {PNG_OUT}')


if __name__ == '__main__':
    main()
