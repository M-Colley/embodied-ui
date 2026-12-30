"""Tests for public dataset ETL adapters and Dryden/von Karman turbulence."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from embodied_ui import (
    DiscreteGustEvent,
    TurbulenceSpec,
    aerial_cruise_trajectory,
    dryden_turbulence_trajectory,
    ingest_evtol_flight_telemetry,
    ingest_opensim_walking_mot,
    ingest_shl_imu_motion,
    ingest_waymo_vehicle_trajectory,
    inject_urban_canyon_gusts,
    von_karman_turbulence_trajectory,
)


def test_ingest_waymo_vehicle_trajectory_recovers_centripetal_acc(
    tmp_path: Path,
) -> None:
    # Circular turn: R=40 m, v=10 m/s -> omega=0.25 rad/s, a_lat=2.5 m/s^2 (+Y)
    radius = 40.0
    speed = 10.0
    omega = speed / radius
    records = []
    for k in range(101):
        t = k * 0.05
        theta = omega * t
        heading = theta + 0.5 * math.pi
        records.append(
            {
                "time_micros": int(round(t * 1e6)),
                "center_x": radius * math.cos(theta),
                "center_y": radius * math.sin(theta),
                "center_z": 0.0,
                "heading": heading,
                "velocity_x": -speed * math.sin(theta),
                "velocity_y": speed * math.cos(theta),
                "velocity_z": 0.0,
            }
        )
    json_path = tmp_path / "waymo_segment.json"
    json_path.write_text(json.dumps({"states": records}), encoding="utf-8")

    traj = ingest_waymo_vehicle_trajectory(json_path, dt=0.02)
    mid = slice(20, -20)
    assert float(np.mean(traj.lin_acc[mid, 1])) == pytest.approx(2.5, rel=0.03)
    assert float(np.mean(np.abs(traj.lin_acc[mid, 0]))) < 0.05
    assert float(np.mean(traj.ang_vel[mid, 2])) == pytest.approx(0.25, rel=0.03)


def test_ingest_opensim_walking_mot_parses_header_and_converts_axes() -> None:
    cols = (
        "time\tpelvis_tilt\tpelvis_list\tpelvis_rotation\t"
        "pelvis_tx\tpelvis_ty\tpelvis_tz\tknee_angle_r"
    )
    lines = [
        "Coordinates",
        "version=1",
        "nRows=51",
        "nColumns=8",
        "inDegrees=yes",
        "endheader",
        cols,
    ]
    for k in range(51):
        t = k * 0.02
        tx = 1.3 * t
        ty = 0.92 + 0.03 * math.sin(2.0 * math.pi * 2.0 * t)
        tz = 0.02 * math.sin(2.0 * math.pi * 1.0 * t)
        lines.append(f"{t:.4f}\t-4.0\t2.0\t0.0\t{tx:.5f}\t{ty:.5f}\t{tz:.5f}\t-25.0")

    traj, channels = ingest_opensim_walking_mot("\n".join(lines), dt=0.01)
    assert len(traj.times) == 101
    assert "knee_angle_r" in channels
    assert float(np.std(traj.lin_acc[:, 2])) > 0.2


def test_ingest_shl_imu_motion_removes_gravity_via_quaternion(
    tmp_path: Path,
) -> None:
    # Stationary sensor tilted 30 deg about X: free lin_acc must be ~0
    half = math.radians(15.0)
    qw, qx, qy, qz = math.cos(half), math.sin(half), 0.0, 0.0
    g = 9.80665
    ay_raw = g * math.sin(math.radians(30.0))
    az_raw = g * math.cos(math.radians(30.0))
    rows = []
    for k in range(60):
        t_ms = 1000 + k * 10
        row = (
            f"{t_ms} 0.0 {ay_raw:.6f} {az_raw:.6f} 0.0 0.0 0.0 "
            f"0.1 0.2 0.3 {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}"
        )
        rows.append(row)
    shl_file = tmp_path / "Hips_Motion.txt"
    shl_file.write_text("\n".join(rows), encoding="utf-8")

    traj = ingest_shl_imu_motion(shl_file, dt=0.01, remove_gravity=True)
    assert float(np.max(np.abs(traj.lin_acc))) < 1e-4


def test_ingest_evtol_ned_telemetry_and_dryden_von_karman_gusts() -> None:
    ned_rows = [
        {
            "time_s": k * 0.02,
            "ax": 0.4,
            "ay": 1.2,
            "az": -0.8,
            "p": 0.05,
            "q": -0.10,
            "r": 0.15,
        }
        for k in range(51)
    ]
    flight = ingest_evtol_flight_telemetry(ned_rows, dt=0.02, frame_convention="ned")
    assert float(flight.lin_acc[10, 0]) == pytest.approx(0.4)
    assert float(flight.lin_acc[10, 1]) == pytest.approx(-1.2)
    assert float(flight.lin_acc[10, 2]) == pytest.approx(0.8)

    light = TurbulenceSpec.from_severity("light", altitude_m=120.0)
    severe = TurbulenceSpec.from_severity("severe", altitude_m=120.0)
    t_dry_light = dryden_turbulence_trajectory(6.0, dt=0.02, spec=light, seed=3)
    t_dry_sev = dryden_turbulence_trajectory(6.0, dt=0.02, spec=severe, seed=3)
    t_vk_sev = von_karman_turbulence_trajectory(6.0, dt=0.02, spec=severe, seed=3)

    assert float(np.std(t_dry_sev.lin_acc)) > 2.0 * float(np.std(t_dry_light.lin_acc))
    assert float(np.std(t_vk_sev.lin_acc)) > 2.0 * float(np.std(t_dry_light.lin_acc))

    calm_cruise = aerial_cruise_trajectory(4.0, dt=0.01, turbulence_std=0.02, seed=1)
    ev = DiscreteGustEvent(
        onset_s=1.0, duration_s=1.0, peak_lin_acc_flu=(0.0, 0.0, 3.0)
    )
    gusted = inject_urban_canyon_gusts(calm_cruise, events=[ev])
    peak_heave = float(np.max(gusted.lin_acc[:, 2] - calm_cruise.lin_acc[:, 2]))
    assert peak_heave == pytest.approx(3.0, abs=0.05)
