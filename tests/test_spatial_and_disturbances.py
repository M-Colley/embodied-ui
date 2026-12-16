"""Tests for dynamic spatial anchoring, enclosure boundaries, and 6-DOF disturbances."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from embodied_ui import (
    BoundaryTracker,
    Pose,
    SpatialAnchorConfig,
    SpatialAnchorController,
    WorkspaceBoundary,
    aerial_cruise_trajectory,
    dalembert_body_wrenches,
    ground_maneuver_trajectory,
    imu_trace_trajectory,
    sample_trajectory,
    walking_gait_trajectory,
)


def _pose_rpy_flu(
    roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0, pos=(0.0, 0.0, 0.0)
) -> Pose:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Pose.from_matrix(rz @ ry @ rx, pos)


def test_spatial_anchor_modes_and_mocap_writing() -> None:
    # 1. World-locked ignores subsequent mount translations/rotations
    world_ctrl = SpatialAnchorController(
        SpatialAnchorConfig(mode="world_locked", distance=0.5, smoothing_tau_s=0.0)
    )
    p_init = world_ctrl.reset(mount_pose=Pose((1.0, 0.0, 0.0)))
    p_after = world_ctrl.step(
        0.02, mount_pose=_pose_rpy_flu(yaw=0.6, pos=(5.0, 2.0, 0.0))
    )
    np.testing.assert_allclose(p_after.pos, p_init.pos, atol=1e-12)
    np.testing.assert_allclose(p_after.quat, p_init.quat, atol=1e-12)

    # 2. Lazy-follow holds inside deadzone and moves outside deadzone with yaw_gain
    lazy_ctrl = SpatialAnchorController(
        SpatialAnchorConfig(
            mode="lazy_follow",
            distance=0.6,
            yaw_gain=1.5,
            deadzone_rad=0.10,
            smoothing_tau_s=0.0,
        )
    )
    p0 = lazy_ctrl.reset(head_pose=_pose_rpy_flu(yaw=0.0))
    # 0.04 rad * 1.5 = 0.06 rad < 0.10 rad deadzone -> unchanged
    p_small = lazy_ctrl.step(0.02, head_pose=_pose_rpy_flu(yaw=0.04))
    np.testing.assert_allclose(p_small.pos, p0.pos, atol=1e-12)
    # 0.20 rad * 1.5 = 0.30 rad > 0.10 rad deadzone -> shifts left (+y in FLU)
    p_large = lazy_ctrl.step(0.02, head_pose=_pose_rpy_flu(yaw=0.20))
    assert p_large.pos[1] > 0.10

    # 3. Horizon stabilization cancels mount roll/pitch while keeping translation & yaw
    stab_ctrl = SpatialAnchorController(
        SpatialAnchorConfig(
            mode="mount_locked",
            distance=0.5,
            horizon_stabilize=True,
            smoothing_tau_s=0.0,
        )
    )
    tilted_mount = _pose_rpy_flu(roll=0.35, pitch=-0.25, yaw=0.0, pos=(0.0, 0.0, 1.0))
    p_stab = stab_ctrl.reset(mount_pose=tilted_mount)
    np.testing.assert_allclose(p_stab.pos, (0.5, 0.0, 1.0), atol=1e-12)

    # 4. Write directly to MuJoCo mocap body
    spec = mujoco.MjSpec()
    b = spec.worldbody.add_body(name="panel_mocap", mocap=True)
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.01])
    model = spec.compile()
    data = mujoco.MjData(model)
    SpatialAnchorController.write_mocap(model, data, "panel_mocap", p_stab)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(
        data.xpos[model.body("panel_mocap").id], p_stab.pos, atol=1e-12
    )


def test_workspace_boundary_warnings_and_tracker() -> None:
    boundary = WorkspaceBoundary.from_box(
        center=(0.4, 0.0, 1.0),
        half_extents=(0.45, 0.40, 0.50),
        warning_margin=0.10,
        shoulder_anchor=(0.0, -0.18, 1.15),
        max_reach=0.62,
    )
    tracker = BoundaryTracker(boundary)

    # Safe interior pose
    ev_safe = tracker.record({"right_hand": (0.35, -0.10, 1.05)}, radii=0.03)
    assert not ev_safe.violated
    assert ev_safe.warning_level == pytest.approx(0.0)
    assert ev_safe.reach_exceedance == pytest.approx(0.0)

    # Warning zone near right wall (y = -0.40, hand at -0.33, r = 0.03 -> 0.04 m)
    ev_warn = tracker.record({"right_hand": (0.35, -0.33, 1.05)}, radii=0.03)
    assert not ev_warn.violated
    assert ev_warn.nearest_wall == "right"
    assert ev_warn.warning_level == pytest.approx(0.6, abs=1e-9)

    # Penetrating front wall (x = 0.85) and exceeding reach envelope
    ev_pen = tracker.record({"right_hand": (0.87, -0.18, 1.15)}, radii=0.02)
    assert ev_pen.violated
    assert ev_pen.nearest_wall == "front"
    assert ev_pen.warning_level == pytest.approx(1.0)
    assert ev_pen.reach_exceedance > 0.20

    summary = tracker.summary()
    assert summary["steps"] == 3.0
    assert summary["violation_fraction"] == pytest.approx(1.0 / 3.0)
    assert summary["reach_violation_fraction"] == pytest.approx(1.0 / 3.0)
    assert summary["max_penetration_m"] == pytest.approx(0.04, abs=1e-9)


def test_disturbance_trajectories_and_dalembert_wrenches() -> None:
    ground = ground_maneuver_trajectory(6.0, dt=0.02, seed=7)
    aerial = aerial_cruise_trajectory(8.0, dt=0.02, gust_rate_hz=0.8, seed=11)
    walking = walking_gait_trajectory(5.0, dt=0.01, step_freq_hz=2.0, seed=3)

    for traj in (ground, aerial, walking):
        assert traj.lin_acc.shape == (len(traj.times), 3)
        assert traj.ang_vel.shape == (len(traj.times), 3)
        assert traj.ang_acc.shape == (len(traj.times), 3)
        assert np.isfinite(traj.lin_acc).all()
        assert np.isfinite(traj.ang_vel).all()
        kwargs = traj.as_base_profile_kwargs()
        assert set(kwargs) == {"times", "lin_acc", "ang_vel", "ang_acc"}

    # Walking vertical acceleration peak frequency matches step_freq_hz (~2.0 Hz)
    freqs = np.fft.rfftfreq(len(walking.times), d=0.01)
    spec = np.abs(np.fft.rfft(walking.lin_acc[:, 2]))
    dominant_hz = float(freqs[int(np.argmax(spec[1:])) + 1])
    assert abs(dominant_hz - 2.0) <= 0.25

    # IMU trace ingestion and D'Alembert wrench verification on a MuJoCo pendulum mass
    t_imu = np.linspace(0.0, 1.0, 51)
    acc_imu = np.tile(np.array([[2.0, -1.0, 0.5]]), (51, 1))
    gyro_imu = np.zeros((51, 3))
    imu_traj = imu_trace_trajectory(t_imu, acc_imu, gyro_imu)
    mid_sample = sample_trajectory(imu_traj, 0.5)
    np.testing.assert_allclose(mid_sample.lin_acc, (2.0, -1.0, 0.5), atol=1e-12)

    spec_mj = mujoco.MjSpec()
    body = spec_mj.worldbody.add_body(name="payload", pos=[0.3, 0.0, 0.0])
    jnt = body.add_joint(type=mujoco.mjtJoint.mjJNT_FREE)
    assert jnt is not None
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0.0, 0.0], mass=2.5)
    model = spec_mj.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    wrenches = dalembert_body_wrenches(model, data, mid_sample)
    b_id = model.body("payload").id
    np.testing.assert_allclose(
        wrenches[b_id, :3], -2.5 * np.array([2.0, -1.0, 0.5]), atol=1e-12
    )
