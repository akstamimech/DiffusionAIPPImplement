"""
Where the CMA-ES gain model takes its predicted measurements along a planned spline, old against fixed, with what the
simulator actually measures in flight as the reference.

    python analysis/sensor_model_visual.py

Rows: old model (every 4th of the 41 spline samples, then 64 measurement rows for the whole plan),
fixed model (a camera position every 8 m of path, at most 32, at most 16 rows per position),
flight (a measurement every 2 m step, the full footprint).
Columns: a short plan and a long plan with the same 8 control waypoints at 20 m altitude.
Colour: how many predicted measurement rows include the cell. Dots: camera positions. Title: predicted masked variance
reduction on a fresh belief and that gain per metre of path, the quantity CMA-ES maximizes.
Writes results/sensor_model_visual.png.
"""
import importlib
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
XS = np.arange(0, 101, 2.0)
Z = 20.0


def model(spacing, rows, max_positions=32):
    os.environ["SENSOR_POSITION_SPACING"] = str(spacing)
    os.environ["SENSOR_ROWS_PER_POSITION"] = str(rows)
    os.environ["SENSOR_MAX_POSITIONS"] = str(max_positions)
    import functions as F
    return importlib.reload(F)


def plan(scale):
    """8 control waypoints of a gently curving path from (20, 30), stretched by `scale`"""
    shape = np.array([[1.5, 0.6], [3.0, 1.8], [4.2, 3.4], [5.0, 5.2], [5.4, 7.1], [6.4, 8.6], [7.8, 9.6], [9.4, 10.1]])
    return 20.0, 30.0, [(20.0 + scale * dx, 30.0 + scale * dy, Z) for dx, dy in shape]


def length(sp):
    p = np.asarray(sp)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def sequential_gain(F, P, mask, sp, spacing):
    """masked variance reduction of flying the plan with a full-footprint measurement every `spacing` metres, one Kalman
    update per position as in the simulator (the reduction does not depend on the measured values)"""
    pts = np.asarray(sp)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    P = P.copy()
    before = np.trace(P[np.ix_(mask, mask)]) if not mask.all() else np.trace(P)
    for st in np.arange(int(arc[-1] // spacing) + 1) * spacing:
        x, y, z = (np.interp(st, arc, pts[:, k]) for k in range(3))
        fov = F.fov_grid_points(float(XS[np.argmin(abs(XS - x))]), float(XS[np.argmin(abs(XS - y))]), z, XS, XS, 60.0)
        H, ids = F.build_sensor_matrix(fov, z, XS, XS, return_block_ids=True)
        if H.shape[0] == 0:
            continue
        Rn = F.build_correlated_noise_covariance(ids, F.noise_model(z))
        H, _, Rn = F.compress_shared_sensor_rows(H, None, Rn, ids)
        H = H.toarray() if hasattr(H, "toarray") else np.asarray(H)
        PH = P @ H.T
        S = H @ PH + Rn
        P = P - PH @ np.linalg.solve(S, PH.T)
    return before - np.trace(P)


def cameras(sp, spacing, maxpos):
    """the camera positions future_sensor_model_3d uses (same rule)"""
    pts = np.asarray(sp)
    if spacing <= 0:
        sel = list(pts[::4])
        if not np.allclose(sel[-1], pts[-1]):
            sel.append(pts[-1])
        return np.asarray(sel)[:, :2]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = int(arc[-1] // spacing) + 1
    st = np.linspace(0, arc[-1], maxpos) if n > maxpos else np.arange(n) * spacing
    if n <= maxpos and arc[-1] - st[-1] > 0.5 * spacing:
        st = np.append(st, arc[-1])
    return np.array([[np.interp(s, arc, pts[:, k]) for k in range(2)] for s in st])


def counts(sensor):
    s = sensor.tocsr() if hasattr(sensor, "tocsr") else sensor
    return (np.asarray((s != 0).sum(axis=0)).ravel()).reshape(51, 51)


def main():
    variants = [("Old model: every 4th spline sample, 64 rows in total", 0, 0, 32, 64),
                ("Fixed model: a position every 8 m, 16 rows per position", 8, 16, 32, None),
                ("Flight: a measurement every 2 m, full footprint", 2, 0, 1000, None)]
    plans = [("Short plan", 1.0), ("Long plan", 8.0)]
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 15), constrained_layout=True)
    summary = {}
    for r, (vname, spacing, rows, maxpos, cap) in enumerate(variants):
        F = model(spacing, rows, maxpos)
        P = F.initialize_gp()[3]
        mask = np.ones(P.shape[0], bool)
        for c, (pname, scale) in enumerate(plans):
            x0, y0, wps = plan(scale)
            sp = F.build_spline_trajectory_3d(x0, y0, Z, wps, samples_per_segment=5)
            sensor, R = F.future_sensor_model_3d(sp, XS, XS, max_measurements=cap)
            flight = r == 2
            gain = sequential_gain(F, P, mask, sp, spacing) if flight else F.masked_expected_variance_reduction_from_sensor(P, mask, sensor, R)
            L = length(sp)
            cams = cameras(sp, spacing, maxpos)[:, :2] if not flight else np.asarray([c for c in cameras(sp, spacing, 10 ** 6)])[:, :2]
            summary[(r, c)] = gain / L
            ax = axes[r, c]
            cnt = counts(sensor)
            im = ax.imshow(np.ma.masked_where(cnt == 0, cnt), origin="lower", extent=[-1, 101, -1, 101], cmap="viridis", vmin=1)
            p = np.asarray(sp)
            ax.plot(p[:, 0], p[:, 1], color="crimson", lw=1.4)
            ax.plot(cams[:, 0], cams[:, 1], "o", ms=4, mfc="white", mec="k", mew=0.7)
            ax.plot([q[0] for q in wps], [q[1] for q in wps], "x", color="crimson", ms=5)
            ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
            ax.set_title(f"{pname} ({L:.0f} m): {len(cams)} positions, {sensor.shape[0]} rows\n"
                         f"predicted gain {gain:.2f}, per metre {gain / L:.4f}", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).set_label("rows that include the cell", fontsize=8)
        axes[r, 0].set_ylabel(vname, fontsize=10)
    for r, (vname, *_rest) in enumerate(variants):
        print(f"{vname}: gain per metre short {summary[(r, 0)]:.4f}, long {summary[(r, 1)]:.4f}, long/short {summary[(r, 1)] / summary[(r, 0)]:.2f}")
    out = ROOT / "results" / "sensor_model_visual.png"
    fig.savefig(out, dpi=150)
    print("written", out)


if __name__ == "__main__":
    main()
