# ACRL_PX4_offboard

PX4 offboard control scripts for the ACRL drones. Three projects share one
geometric-control core.

> **This is not a colcon package.** There is no `package.xml` or `setup.py` —
> the scripts are run directly with `python3`. The stale `build/` and
> `install/` directories carry `COLCON_IGNORE` and are not used.

## Layout

| Directory     | Contents |
|---------------|----------|
| `control/`    | Geometric controllers. |
| `parameters/` | Drone parameter sets (mass, inertia, gains, thrust scale). |
| `traj/`       | Trajectory generators. |
| `ring/`       | **Ring drone — the current active project.** |
| `perch/`      | Perching and visual-servoing runners (previous drone). |
| `throw/`      | Ball-throwing runners (previous drone). |
| `tools/`      | Log analysis, plotting, and helpers. |
| `archive/`    | Superseded or one-off scripts kept for reference. |
| `logs/`       | Flight logs (`data-*.csv`) and generated plots. Git-ignored. |

`control/`, `parameters/` and `traj/` are shared by all three projects rather
than duplicated per project, because the dependencies do not follow project
lines — the perch runners import `traj.throw_traj`, and nearly every runner
imports `control.quadrotor_geoCtrl`.

The layout and import paths deliberately match the simulation repo, so
controller and trajectory files can be copied between the two without editing
imports.

## Running

Run a runner directly; it locates the shared packages on its own:

```bash
python3 ring/ring_circle.py
```

Each runner in `ring/`, `perch/`, `throw/` and `archive/` starts with a short
bootstrap that puts the package root on `sys.path`:

```python
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
```

This is needed because Python puts the *script's own* directory on `sys.path`,
not the working directory, so a runner in a subfolder cannot otherwise import
`control.*`, `parameters.*` or `traj.*`. Keep those two lines when adding a
new runner.

Logs are written to the working directory you launch from. Move them into
`logs/` (or launch from there) so the analysis tool finds them.

## Analysing a flight

```bash
python3 tools/data_analysis_forNewLogging.py              # newest log in logs/
python3 tools/data_analysis_forNewLogging.py path/to.csv  # a specific log
python3 tools/data_analysis_forNewLogging.py --show       # interactive, needs a display
```

Runs headless by default and writes PNGs next to the CSV, so it works over SSH
inside the container. It prints full-run and segment RMS position tracking
error and plots position, attitude, velocity, angular velocity and commands
(plus L1 predictor internals when the log has the 49-column L1 format).

## Ring drone stack

| Role | File |
|------|------|
| Runner | `ring/ring_circle.py` |
| Controller | `control/quadrotor_geoCtrl.py` |
| Parameters | `parameters/ringdrone_params.py` |
| Trajectory | `traj/circular_traj.py` |

### Frame convention

The PX4 ↔ controller conversion is **not** the standard NED↔ENU swap. It
negates y and z (and `q2`/`q3`, `w_y`/`w_z`) rather than exchanging x and y —
see `vehicle_odometry_callback`. The controller works entirely in ENU. Any
code moved in or out must match this exactly.

### Motion capture

OptiTrack via VRPN, in metres:

```
Motive -> vrpn_mocap -> /vrpn_mocap/<name>/pose
       -> frame_up/optitrack_frame_node -> /vicon/<name>/<name>
       -> px4_xavier_py -> /fmu/in/vehicle_visual_odometry
```

The `/vicon/...` topic name is retained from the previous Vicon setup so the
PX4 bridge did not have to change. The old Vicon path used
`vicon_receiver/Position` in **millimetres**; the current path is
`geometry_msgs/PoseStamped` in **metres**, so no unit scaling is applied.
