#!/usr/bin/env python3
"""
Analyse a geometric-controller log CSV (as written by quadrotor_geoCtrl.py).

Runs headless: no tkinter file dialog, no X display needed. By default it
picks the newest data-*.csv in the current directory and writes PNGs next
to it.

Usage:
    python3 data_analysis_forNewLogging.py                  # newest data-*.csv
    python3 data_analysis_forNewLogging.py data-....csv     # a specific log
    python3 data_analysis_forNewLogging.py --show           # interactive window
    python3 data_analysis_forNewLogging.py --outdir plots/  # where PNGs go
    python3 data_analysis_forNewLogging.py --segment 200 1200
"""

import argparse
import glob
import os
import sys
import warnings

import numpy as np

# The Axes3D import warning from a mixed matplotlib install is noise here:
# this script only draws 2D plots.
warnings.filterwarnings("ignore", message=".*Unable to import Axes3D.*")

import matplotlib

from scipy.spatial.transform import Rotation


# Column layout written by QuadGeoCtrl. Both variants share the first 41.
N_COLS_BASE = 41
N_COLS_L1 = 49

COLS = {
    "t":       (0, 1),
    "x":       (1, 4),
    "x_des":   (4, 7),
    "R":       (7, 16),
    "R_des":   (16, 25),
    "v":       (25, 28),
    "v_des":   (28, 31),
    "w":       (31, 34),
    "w_des":   (34, 37),
    "cmd_f":   (37, 38),
    "cmd_w":   (38, 41),
    # L1 only
    "v_L1":        (41, 44),
    "v_hat":       (44, 47),
    "sigma_m_hat": (47, 48),
    "f_ad":        (48, 49),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv_file", nargs="?", default=None,
                   help="log to analyse (default: newest data-*.csv in cwd)")
    p.add_argument("--show", action="store_true",
                   help="open interactive windows instead of saving PNGs")
    p.add_argument("--outdir", default=None,
                   help="directory for PNGs (default: alongside the CSV)")
    p.add_argument("--segment", nargs=2, type=int, metavar=("START", "END"),
                   default=(200, 1200),
                   help="row range for the segment RMS report (default: 200 1200)")
    return p.parse_args()


def pick_latest_csv():
    """
    Newest data-*.csv, searching the package logs/ directory first and then
    the current directory, so this works whether it is run from tools/ or
    from wherever the logs happen to be.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    search_dirs = [
        os.path.normpath(os.path.join(here, "..", "logs")),  # tools/ -> ../logs
        os.path.join(os.getcwd(), "logs"),
        os.getcwd(),
    ]

    candidates = []
    for directory in search_dirs:
        candidates.extend(glob.glob(os.path.join(directory, "data-*.csv")))

    if not candidates:
        sys.exit("No data-*.csv found in any of:\n  %s\nPass a path explicitly."
                 % "\n  ".join(search_dirs))
    return max(candidates, key=os.path.getmtime)


def load_log(path):
    """
    Read the CSV into a float array, tolerating a truncated final row.

    The controller appends a row per control cycle and the node is often
    killed mid-write, so the last line can be short. Rows whose width does
    not match the header are skipped with a warning rather than crashing.
    """
    if not os.path.isfile(path):
        sys.exit("No such file: %s" % path)

    with open(path, "r") as fh:
        header = fh.readline().strip()
        if not header:
            sys.exit("%s is empty (no header row)." % path)
        n_cols = len(header.split(","))

        rows, skipped = [], 0
        for line in fh:
            line = line.strip()
            if not line:
                continue
            fields = line.split(",")
            if len(fields) != n_cols:
                skipped += 1
                continue
            try:
                rows.append([float(f) for f in fields])
            except ValueError:
                skipped += 1

    if skipped:
        print("Note: skipped %d malformed row(s) (likely a truncated tail)." % skipped)

    if not rows:
        sys.exit("%s has a header but no data rows — the run logged nothing.\n"
                 "  (A flight that never reached the MISSION phase produces this.)"
                 % path)

    data = np.asarray(rows)
    if data.shape[1] not in (N_COLS_BASE, N_COLS_L1):
        sys.exit("Unexpected column count %d in %s (expected %d or %d)."
                 % (data.shape[1], path, N_COLS_BASE, N_COLS_L1))

    print("Loaded %s: %d rows x %d cols" % (path, data.shape[0], data.shape[1]))
    return data


def col(data, name):
    """Slice a named block out of the log array."""
    lo, hi = COLS[name]
    block = data[:, lo:hi]
    return block[:, 0] if hi - lo == 1 else block


def to_euler(flat_rotations):
    """(N,9) row-major rotation matrices -> (N,3) roll/pitch/yaw in degrees."""
    mats = flat_rotations.reshape(-1, 3, 3)
    return Rotation.from_matrix(mats).as_euler("xyz", degrees=True)


def report_rms(error, segment):
    """Print full-run and segment RMS position tracking error."""
    def rms(e):
        return np.sqrt(np.mean(np.sum(e ** 2, axis=1)))

    print("\n--- Position tracking error ---")
    print("Full RMS:        %.4f m" % rms(error))
    for i, axis in enumerate("xyz"):
        print("Full RMS on %s:   %.4f m" % (axis, np.sqrt(np.mean(error[:, i] ** 2))))

    # Clamp the requested window to what the log actually contains, so a short
    # run reports on what it has instead of returning nan from an empty slice.
    start, end = segment
    start = max(0, min(start, len(error)))
    end = max(start, min(end, len(error)))
    if end - start < 2:
        print("\nSegment [%d:%d] has too few rows for a segment RMS "
              "(log is %d rows) — skipping." % (segment[0], segment[1], len(error)))
        return

    seg = error[start:end]
    print("\nSegment [%d:%d] (%d rows)" % (start, end, len(seg)))
    print("Segment RMS:      %.4f m" % rms(seg))
    for i, axis in enumerate("xyz"):
        print("Segment RMS on %s: %.4f m" % (axis, np.sqrt(np.mean(seg[:, i] ** 2))))


def triple_plot(plt, t, actual, desired, labels, ylabel, title):
    """Three stacked axes: measured vs desired for one 3-vector quantity."""
    fig, axs = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for i in range(3):
        axs[i].plot(t, actual[:, i], label=labels[i], color="r")
        if desired is not None:
            axs[i].plot(t, desired[:, i], label=labels[i] + "_des", color="b")
        axs[i].legend()
        axs[i].set_ylabel(ylabel)
        axs[i].grid(alpha=0.3)
    axs[0].set_title(title)
    axs[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    return fig


def main():
    args = parse_args()

    csv_file = args.csv_file or pick_latest_csv()

    # Choose a backend before pyplot is imported. Saving PNGs is the default
    # because this normally runs over SSH inside the container, where there
    # is no display to connect to.
    interactive = False
    if args.show:
        if os.environ.get("DISPLAY") or sys.platform == "darwin":
            interactive = True
        else:
            print("--show requested but DISPLAY is unset; saving PNGs instead.")
    if not interactive:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load_log(csv_file)
    is_L1 = data.shape[1] == N_COLS_L1
    print("Format: %s" % ("L1 (49 cols)" if is_L1 else "baseline (41 cols)"))

    t = col(data, "t")
    x, x_des = col(data, "x"), col(data, "x_des")
    v, v_des = col(data, "v"), col(data, "v_des")
    w, w_des = col(data, "w"), col(data, "w_des")
    cmd_f, cmd_w = col(data, "cmd_f"), col(data, "cmd_w")
    rpy = to_euler(col(data, "R"))
    rpy_des = to_euler(col(data, "R_des"))

    report_rms(x - x_des, args.segment)

    figs = [
        ("position", triple_plot(plt, t, x, x_des, ["x", "y", "z"],
                                 "pos [m]", "Position Over Time")),
        ("attitude", triple_plot(plt, t, rpy, rpy_des, ["roll", "pitch", "yaw"],
                                 "angle [deg]", "Euler Angles Over Time")),
        ("velocity", triple_plot(plt, t, v, v_des, ["vx", "vy", "vz"],
                                 "velocity [m/s]", "Velocity Over Time")),
        ("angular_velocity", triple_plot(plt, t, w, w_des, ["wx", "wy", "wz"],
                                         "ang. vel [rad/s]",
                                         "Angular Velocity Over Time")),
    ]

    # Commands
    fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    axs[0].plot(t, cmd_f, label="cmd_f", color="r")
    axs[0].legend(); axs[0].set_ylabel("thrust [N]"); axs[0].grid(alpha=0.3)
    axs[0].set_title("Geometric Control Commands Over Time")
    for i, (lbl, c) in enumerate(zip(["cmd_wx", "cmd_wy", "cmd_wz"], "rgb")):
        axs[1].plot(t, cmd_w[:, i], label=lbl, color=c)
    axs[1].legend(); axs[1].set_ylabel("ang. vel [rad/s]"); axs[1].grid(alpha=0.3)
    axs[1].set_xlabel("Time [s]")
    fig.tight_layout()
    figs.append(("commands", fig))

    if is_L1:
        # NOTE: v_L1 is the velocity the L1 predictor actually saw (offset-shifted
        # if the controller was built with a non-zero offset), which is not
        # necessarily the logged state velocity above. Keep them distinct.
        v_L1 = col(data, "v_L1")
        v_hat = col(data, "v_hat")
        sigma_m_hat = col(data, "sigma_m_hat")
        f_ad = col(data, "f_ad")

        fig, axs = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
        for i, lbl in enumerate(["vx", "vy", "vz"]):
            axs[i].plot(t, v_L1[:, i], label=lbl, color="r")
            axs[i].plot(t, v_hat[:, i], label=lbl + "_hat", color="b")
            axs[i].legend(); axs[i].set_ylabel("velocity [m/s]"); axs[i].grid(alpha=0.3)
        axs[0].set_title("L1 Specifics")
        axs[3].plot(t, sigma_m_hat, label="sigma_hat", color="r")
        axs[3].plot(t, -f_ad, label="-f_ad", color="b")
        axs[3].legend(); axs[3].set_ylabel("force [N]"); axs[3].grid(alpha=0.3)
        axs[3].set_xlabel("Time [s]")
        fig.tight_layout()
        figs.append(("L1", fig))

    if interactive:
        plt.show()
    else:
        outdir = args.outdir or (os.path.dirname(os.path.abspath(csv_file)))
        os.makedirs(outdir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(csv_file))[0]
        print("\n--- Plots ---")
        for name, fig in figs:
            out = os.path.join(outdir, "%s_%s.png" % (stem, name))
            fig.savefig(out, dpi=150)
            print(out)
        print("\nCopy them off with:")
        print("  scp orin@192.168.112.163:%s/%s_*.png ." % (outdir, stem))


if __name__ == "__main__":
    main()
