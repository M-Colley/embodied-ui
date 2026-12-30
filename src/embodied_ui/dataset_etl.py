"""ETL adapters converting public vehicle, gait, IMU, and flight datasets."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from .disturbances import _integrate_kinematics
from .frames import _finite
from .motion import MotionTrajectory

GRAVITY_MPS2 = 9.80665


def _resample_columns(
    src_times: NDArray[np.float64],
    src_matrix: NDArray[np.float64],
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    step = _finite(dt, "dt")
    if step <= 0.0:
        raise ValueError("dt must be positive")
    if src_times.ndim != 1 or len(src_times) < 2:
        raise ValueError("Dataset requires at least 2 timestamps")
    if np.any(np.diff(src_times) <= 0.0):
        raise ValueError("Dataset timestamps must be strictly increasing")
    t0 = float(src_times[0])
    duration = float(src_times[-1] - t0)
    if duration < step:
        msg = f"Duration {duration:.4f}s is shorter than dt={step:.4f}s"
        raise ValueError(msg)

    n_out = int(math.floor(duration / step)) + 1
    grid = np.arange(n_out, dtype=np.float64) * step
    shifted = src_times - t0
    cols = [
        np.interp(grid, shifted, src_matrix[:, j]) for j in range(src_matrix.shape[1])
    ]
    return grid, np.column_stack(cols)


def _load_records(
    source: str | Path | Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        text = path.read_text(encoding="utf-8").strip()
        is_json = (
            path.suffix.lower() == ".json"
            or text.startswith("[")
            or text.startswith("{")
        )
        if is_json:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                rows = (
                    parsed.get("states")
                    or parsed.get("frames")
                    or parsed.get("records")
                )
                if not isinstance(rows, list):
                    msg = "JSON object needs a 'states', 'frames', or 'records' list"
                    raise ValueError(msg)
                return [dict(r) for r in rows]
            if isinstance(parsed, list):
                return [dict(r) for r in parsed]
            raise ValueError("Unsupported JSON dataset structure")
        reader = csv.DictReader(text.splitlines())
        return [dict(row) for row in reader]
    return [dict(r) for r in source]


def ingest_waymo_vehicle_trajectory(
    records_or_path: str | Path | Sequence[Mapping[str, Any]],
    *,
    dt: float = 0.01,
) -> MotionTrajectory:
    """Convert Waymo Open Motion vehicle states to a body-frame FLU trajectory.

    Expects records with ``timestamp_s`` (or ``time_micros``), world ENU
    ``velocity_x``/``velocity_y`` (or ``center_x``/``center_y``), and ``heading``.
    """
    rows = _load_records(records_or_path)
    if len(rows) < 2:
        raise ValueError("Waymo trajectory requires at least 2 state records")

    times_list: list[float] = []
    pos_enu: list[list[float]] = []
    vel_enu: list[list[float]] = []
    has_vel = "velocity_x" in rows[0] and "velocity_y" in rows[0]
    headings: list[float] = []

    for r in rows:
        if "timestamp_s" in r and r["timestamp_s"] is not None:
            t = float(r["timestamp_s"])
        elif "time_micros" in r and r["time_micros"] is not None:
            t = float(r["time_micros"]) * 1e-6
        else:
            raise KeyError("Waymo record requires 'timestamp_s' or 'time_micros'")
        times_list.append(t)
        cx = float(r.get("center_x", 0.0))
        cy = float(r.get("center_y", 0.0))
        cz = float(r.get("center_z", 0.0))
        pos_enu.append([cx, cy, cz])
        headings.append(float(r.get("heading", 0.0)))
        if has_vel:
            vel_enu.append(
                [
                    float(r["velocity_x"]),
                    float(r["velocity_y"]),
                    float(r.get("velocity_z", 0.0)),
                ]
            )

    t_arr = np.asarray(times_list, dtype=np.float64)
    p_arr = np.asarray(pos_enu, dtype=np.float64)
    yaw_unwrapped = np.unwrap(np.asarray(headings, dtype=np.float64))
    v_world: NDArray[np.float64] = (
        np.asarray(vel_enu, dtype=np.float64)
        if has_vel
        else np.asarray(np.gradient(p_arr, t_arr, axis=0), dtype=np.float64)
    )
    a_world: NDArray[np.float64] = np.asarray(
        np.gradient(v_world, t_arr, axis=0), dtype=np.float64
    )
    yaw_rate: NDArray[np.float64] = np.asarray(
        np.gradient(yaw_unwrapped, t_arr), dtype=np.float64
    )

    # Project world ENU acceleration into vehicle FLU (+X fwd, +Y left, +Z up)
    cos_yaw = np.cos(yaw_unwrapped)
    sin_yaw = np.sin(yaw_unwrapped)
    ax_flu = cos_yaw * a_world[:, 0] + sin_yaw * a_world[:, 1]
    ay_flu = -sin_yaw * a_world[:, 0] + cos_yaw * a_world[:, 1]
    az_flu = a_world[:, 2]
    lin_acc_src = np.column_stack([ax_flu, ay_flu, az_flu])
    zeros = np.zeros_like(yaw_rate)
    ang_vel_src = np.column_stack([zeros, zeros, yaw_rate])

    combined = np.hstack([lin_acc_src, ang_vel_src])
    grid, resampled = _resample_columns(t_arr, combined, dt)
    return _integrate_kinematics(grid, resampled[:, :3], resampled[:, 3:])


def ingest_opensim_walking_mot(
    path_or_text: str | Path,
    *,
    dt: float = 0.01,
) -> tuple[MotionTrajectory, dict[str, NDArray[np.float64]]]:
    """Parse an OpenSim ``.mot`` / ``.sto`` table into FLU pelvis kinematics.

    Converts OpenSim pelvis coordinates (``+X`` forward, ``+Y`` up, ``+Z`` right)
    into FLU (``+X`` forward, ``+Y`` left, ``+Z`` up).
    """
    is_file = isinstance(path_or_text, Path) or (
        isinstance(path_or_text, str)
        and "\n" not in path_or_text
        and Path(path_or_text).is_file()
    )
    raw_text = (
        Path(path_or_text).read_text(encoding="utf-8") if is_file else str(path_or_text)
    )

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    in_degrees = True
    header_end = -1
    for idx, ln in enumerate(lines):
        low = ln.lower()
        if low.startswith("indegrees"):
            _, val = ln.split("=", 1)
            in_degrees = val.strip().lower() in ("yes", "true", "1")
        elif low == "endheader":
            header_end = idx
            break
    if header_end < 0 or header_end + 2 >= len(lines):
        msg = "OpenSim table missing 'endheader' followed by column names and data"
        raise ValueError(msg)

    col_names = lines[header_end + 1].split()
    if "time" not in col_names:
        raise ValueError("OpenSim table must include a 'time' column")

    rows: list[list[float]] = []
    for ln in lines[header_end + 2 :]:
        if ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) != len(col_names):
            msg = f"Expected {len(col_names)} values, got {len(parts)}"
            raise ValueError(msg)
        rows.append([float(v) for v in parts])
    if len(rows) < 2:
        raise ValueError("OpenSim table requires at least 2 data rows")

    mat = np.asarray(rows, dtype=np.float64)
    col_idx = {name: i for i, name in enumerate(col_names)}
    t_arr = mat[:, col_idx["time"]]
    grid, resampled_mat = _resample_columns(t_arr, mat, dt)
    channels = {name: resampled_mat[:, i] for i, name in enumerate(col_names)}

    def _col(name: str) -> NDArray[np.float64]:
        if name in channels:
            return channels[name]
        return np.zeros(len(grid), dtype=np.float64)

    px_flu = _col("pelvis_tx")
    py_flu = -_col("pelvis_tz")
    pz_flu = _col("pelvis_ty")
    pos_flu = np.column_stack([px_flu, py_flu, pz_flu])

    ang_scale = math.pi / 180.0 if in_degrees else 1.0
    roll = _col("pelvis_list") * ang_scale
    pitch = -_col("pelvis_tilt") * ang_scale
    yaw = _col("pelvis_rotation") * ang_scale

    vel_world: NDArray[np.float64] = np.asarray(
        np.gradient(pos_flu, grid, axis=0), dtype=np.float64
    )
    acc_world: NDArray[np.float64] = np.asarray(
        np.gradient(vel_world, grid, axis=0), dtype=np.float64
    )
    rpy_rates: NDArray[np.float64] = np.column_stack(
        [
            np.asarray(np.gradient(roll, grid), dtype=np.float64),
            np.asarray(np.gradient(pitch, grid), dtype=np.float64),
            np.asarray(np.gradient(yaw, grid), dtype=np.float64),
        ]
    )

    lin_acc_body = np.zeros_like(acc_world)
    for k in range(len(grid)):
        cr, sr = math.cos(roll[k]), math.sin(roll[k])
        cp, sp = math.cos(pitch[k]), math.sin(pitch[k])
        cy, sy = math.cos(yaw[k]), math.sin(yaw[k])
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        r_wb = rz @ ry @ rx
        lin_acc_body[k] = r_wb.T @ acc_world[k]

    return _integrate_kinematics(grid, lin_acc_body, rpy_rates), channels


def ingest_shl_imu_motion(
    path_or_rows: str | Path | NDArray[np.float64] | Sequence[Sequence[float]],
    *,
    dt: float = 0.01,
    remove_gravity: bool = True,
) -> MotionTrajectory:
    """Ingest Sussex-Huawei Locomotion IMU streams into a ``MotionTrajectory``.

    Supports ``timestamp_ms acc_x..z gyr_x..z [mag_x..z ori_w..z ...]`` rows and
    subtracts gravitational specific force using the orientation quaternion.
    """
    if isinstance(path_or_rows, (str, Path)):
        text = Path(path_or_rows).read_text(encoding="utf-8")
        parsed_rows: list[list[float]] = []
        for ln in text.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            vals = [float(tok) for tok in s.replace(",", " ").split()]
            if any(not math.isfinite(v) for v in vals[:7]):
                continue
            parsed_rows.append(vals)
        arr = np.asarray(parsed_rows, dtype=np.float64)
    else:
        arr = np.asarray(path_or_rows, dtype=np.float64)

    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 7:
        raise ValueError("SHL motion table requires shape (N>=2, >=7)")

    t_sec = arr[:, 0] * 1e-3
    acc_dev = arr[:, 1:4].copy()
    gyr_dev = arr[:, 4:7].copy()

    if remove_gravity:
        if arr.shape[1] >= 14 and np.all(np.isfinite(arr[:, 10:14])):
            quats = arr[:, 10:14]
            rot_buf = np.zeros(9, dtype=np.float64)
            g_world = np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float64)
            for k in range(arr.shape[0]):
                q = quats[k]
                q_norm = float(np.linalg.norm(q))
                if q_norm > 1e-6:
                    mujoco.mju_quat2Mat(rot_buf, q / q_norm)
                    r_wb = rot_buf.reshape(3, 3)
                    acc_dev[k] = acc_dev[k] - (r_wb.T @ g_world)
                else:
                    acc_dev[k, 2] -= GRAVITY_MPS2
        else:
            acc_dev -= np.mean(acc_dev, axis=0, keepdims=True)

    # Map smartphone (+X right, +Y forward, +Z up) -> FLU (+X fwd, +Y left, +Z up)
    lin_acc_flu = np.column_stack([acc_dev[:, 1], -acc_dev[:, 0], acc_dev[:, 2]])
    ang_vel_flu = np.column_stack([gyr_dev[:, 1], -gyr_dev[:, 0], gyr_dev[:, 2]])

    combined = np.hstack([lin_acc_flu, ang_vel_flu])
    grid, resampled = _resample_columns(t_sec, combined, dt)
    return _integrate_kinematics(grid, resampled[:, :3], resampled[:, 3:])


def ingest_evtol_flight_telemetry(
    records_or_path: str | Path | Sequence[Mapping[str, Any]],
    *,
    dt: float = 0.01,
    frame_convention: str = "ned",
) -> MotionTrajectory:
    """Ingest NASA VMS or flight-dynamics telemetry into a FLU trajectory."""
    if frame_convention not in ("ned", "flu"):
        raise ValueError("frame_convention must be 'ned' or 'flu'")
    rows = _load_records(records_or_path)
    if len(rows) < 2:
        raise ValueError("Flight telemetry requires at least 2 records")

    t_list: list[float] = []
    acc_list: list[list[float]] = []
    omg_list: list[list[float]] = []
    sign_yz = -1.0 if frame_convention == "ned" else 1.0

    for r in rows:
        t_val = float(r["time_s"] if "time_s" in r else r["timestamp_s"])
        ax = float(r.get("ax", 0.0))
        ay = sign_yz * float(r.get("ay", 0.0))
        az = sign_yz * float(r.get("az", 0.0))
        p_rate = float(r.get("p", r.get("wx", 0.0)))
        q_rate = sign_yz * float(r.get("q", r.get("wy", 0.0)))
        r_rate = sign_yz * float(r.get("r", r.get("wz", 0.0)))
        t_list.append(t_val)
        acc_list.append([ax, ay, az])
        omg_list.append([p_rate, q_rate, r_rate])

    t_arr = np.asarray(t_list, dtype=np.float64)
    src_mat = np.hstack(
        [
            np.asarray(acc_list, dtype=np.float64),
            np.asarray(omg_list, dtype=np.float64),
        ]
    )
    grid, resampled = _resample_columns(t_arr, src_mat, dt)
    return _integrate_kinematics(grid, resampled[:, :3], resampled[:, 3:])
