"""Physics-grounded 6-DOF non-inertial platform and gait disturbance profiles."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import mujoco
import numpy as np
from numpy.typing import NDArray

from .frames import Pose, Quat, Vec3, _finite, vec3
from .motion import MotionSample, MotionTrajectory


def _validate_grid(duration: float, dt: float) -> NDArray[np.float64]:
    dur = _finite(duration, "duration")
    step = _finite(dt, "dt")
    if dur <= 0.0 or step <= 0.0 or dur < step:
        raise ValueError("duration and dt must be positive with duration >= dt")
    n = int(math.floor(dur / step)) + 1
    if n < 2:
        raise ValueError("trajectory requires at least two samples")
    return np.arange(n, dtype=np.float64) * step


def _gauss_markov(
    rng: np.random.Generator,
    n: int,
    dt: float,
    tau: float,
    sigma: float,
) -> NDArray[np.float64]:
    """Stationary Ornstein-Uhlenbeck process with variance ``sigma^2``."""
    out = np.zeros(n, dtype=np.float64)
    if sigma <= 0.0:
        return out
    phi = math.exp(-dt / max(tau, 1e-6))
    scale = sigma * math.sqrt(max(0.0, 1.0 - phi * phi))
    state = float(rng.normal(0.0, sigma))
    out[0] = state
    shocks = rng.normal(0.0, 1.0, size=n - 1)
    for k in range(1, n):
        state = phi * state + scale * float(shocks[k - 1])
        out[k] = state
    return out


def _integrate_kinematics(
    times: NDArray[np.float64],
    lin_acc: NDArray[np.float64],
    ang_vel: NDArray[np.float64],
) -> MotionTrajectory:
    """Integrate body-frame accelerations and rates into a ``MotionTrajectory``."""
    n = len(times)
    ang_acc = np.gradient(ang_vel, times, axis=0)
    lin_vel = np.zeros((n, 3), dtype=np.float64)
    pos = np.zeros(3, dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    poses: list[Pose] = [Pose()]

    for k in range(1, n):
        dt = float(times[k] - times[k - 1])
        rot = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, quat)
        rot_mat = rot.reshape(3, 3)

        acc_world = rot_mat @ (0.5 * (lin_acc[k - 1] + lin_acc[k]))
        v_world_prev = rot_mat @ lin_vel[k - 1]
        v_world = v_world_prev + acc_world * dt
        pos = pos + 0.5 * (v_world_prev + v_world) * dt

        omega_mid = 0.5 * (ang_vel[k - 1] + ang_vel[k])
        mujoco.mju_quatIntegrate(quat, omega_mid, dt)
        quat /= np.linalg.norm(quat)

        mujoco.mju_quat2Mat(rot, quat)
        lin_vel[k] = rot.reshape(3, 3).T @ v_world
        poses.append(
            Pose(
                cast(Vec3, tuple(float(v) for v in pos)),
                cast(Quat, tuple(float(v) for v in quat)),
            )
        )

    return MotionTrajectory(
        times=times,
        lin_acc=lin_acc,
        ang_vel=ang_vel,
        ang_acc=ang_acc,
        lin_vel=lin_vel,
        poses=tuple(poses),
    )


def ground_maneuver_trajectory(
    duration: float,
    *,
    dt: float = 0.02,
    roughness_std: float = 0.30,
    peak_longitudinal_acc: float = 2.0,
    peak_lateral_acc: float = 1.6,
    suspension_roll_gain: float = 0.035,
    suspension_pitch_gain: float = 0.025,
    seed: int = 0,
) -> MotionTrajectory:
    """Generate a ground-vehicle 6-DOF trajectory with maneuvers and road roughness.

    Combines Gauss-Markov road heave/pitch roughness with smooth raised-cosine
    braking/acceleration pulses and lateral cornering transients in FLU axes.
    """
    times = _validate_grid(duration, dt)
    r_std = _finite(roughness_std, "roughness_std")
    a_lon = _finite(peak_longitudinal_acc, "peak_longitudinal_acc")
    a_lat = _finite(peak_lateral_acc, "peak_lateral_acc")
    if r_std < 0.0 or a_lon < 0.0 or a_lat < 0.0:
        raise ValueError("amplitudes and roughness_std must be non-negative")

    rng = np.random.default_rng(seed)
    n = len(times)
    lin_acc = np.zeros((n, 3), dtype=np.float64)
    ang_vel = np.zeros((n, 3), dtype=np.float64)

    # Road surface vertical and lateral micro-roughness
    lin_acc[:, 0] = _gauss_markov(rng, n, dt, tau=0.25, sigma=0.35 * r_std)
    lin_acc[:, 1] = _gauss_markov(rng, n, dt, tau=0.20, sigma=0.50 * r_std)
    lin_acc[:, 2] = _gauss_markov(rng, n, dt, tau=0.08, sigma=r_std)

    # Smooth longitudinal braking/acceleration and lateral lane-change events
    dur = float(times[-1])
    t_cursor = 0.8
    while t_cursor + 1.6 < dur:
        width = float(rng.uniform(1.4, min(3.2, dur - t_cursor)))
        mask = (times >= t_cursor) & (times <= t_cursor + width)
        phase = (times[mask] - t_cursor) / width
        envelope = 0.5 * (1.0 - np.cos(2.0 * np.pi * phase))
        if rng.random() < 0.5:
            sign = -1.0 if rng.random() < 0.55 else 1.0
            amp = sign * float(rng.uniform(0.45, 1.0)) * a_lon
            lin_acc[mask, 0] += amp * envelope
        else:
            sign = -1.0 if rng.random() < 0.5 else 1.0
            amp = sign * float(rng.uniform(0.45, 1.0)) * a_lat
            # Double-sided S-turn or sustained turn
            s_wave = (
                np.sin(2.0 * np.pi * phase) * envelope
                if rng.random() < 0.5
                else envelope
            )
            lin_acc[mask, 1] += amp * s_wave
            ang_vel[mask, 2] += (amp / 12.0) * s_wave
        t_cursor += width + float(rng.uniform(0.8, 2.2))

    # Chassis suspension roll/pitch rates from lateral/longitudinal load derivatives
    ang_vel[:, 0] = -suspension_roll_gain * np.gradient(lin_acc[:, 1], times)
    ang_vel[:, 1] = suspension_pitch_gain * np.gradient(lin_acc[:, 0], times)
    ang_vel[:, 0] += _gauss_markov(rng, n, dt, tau=0.12, sigma=0.04 * r_std)
    ang_vel[:, 1] += _gauss_markov(rng, n, dt, tau=0.12, sigma=0.04 * r_std)

    return _integrate_kinematics(times, lin_acc, ang_vel)


def aerial_cruise_trajectory(
    duration: float,
    *,
    dt: float = 0.02,
    rotor_freq_hz: float = 16.0,
    rotor_vib_amp: float = 0.12,
    turbulence_std: float = 0.22,
    gust_rate_hz: float = 0.18,
    max_gust_acc: float = 1.6,
    seed: int = 0,
) -> MotionTrajectory:
    """Generate an aerial cruise 6-DOF trajectory with discrete wind-gust bursts.

    Superimposes multi-rotor harmonic vibration, continuous Gauss-Markov
    turbulence, and intermittent ``1 - cos`` wind-shear/thermal gust transients.
    """
    times = _validate_grid(duration, dt)
    f_rot = _finite(rotor_freq_hz, "rotor_freq_hz")
    v_amp = _finite(rotor_vib_amp, "rotor_vib_amp")
    t_std = _finite(turbulence_std, "turbulence_std")
    g_rate = _finite(gust_rate_hz, "gust_rate_hz")
    g_max = _finite(max_gust_acc, "max_gust_acc")
    if f_rot <= 0.0 or v_amp < 0.0 or t_std < 0.0 or g_rate < 0.0 or g_max < 0.0:
        raise ValueError("invalid aerial trajectory parameters")

    rng = np.random.default_rng(seed)
    n = len(times)
    lin_acc = np.zeros((n, 3), dtype=np.float64)
    ang_vel = np.zeros((n, 3), dtype=np.float64)

    # Steady rotor blade-passage vibration (aliased smoothly if f_rot > Nyquist)
    omega_r = 2.0 * np.pi * f_rot
    phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    lin_acc[:, 2] += v_amp * np.sin(omega_r * times + phase0)
    lin_acc[:, 1] += 0.35 * v_amp * np.cos(omega_r * times + phase0)

    # Continuous atmospheric Dryden-like turbulence (longer correlation times than road)
    lin_acc[:, 0] += _gauss_markov(rng, n, dt, tau=1.4, sigma=0.6 * t_std)
    lin_acc[:, 1] += _gauss_markov(rng, n, dt, tau=1.2, sigma=0.8 * t_std)
    lin_acc[:, 2] += _gauss_markov(rng, n, dt, tau=0.9, sigma=t_std)
    ang_vel[:, 0] += _gauss_markov(rng, n, dt, tau=1.1, sigma=0.08 * t_std)
    ang_vel[:, 1] += _gauss_markov(rng, n, dt, tau=1.3, sigma=0.07 * t_std)
    ang_vel[:, 2] += _gauss_markov(rng, n, dt, tau=1.8, sigma=0.04 * t_std)

    # Intermittent discrete 1-cos thermal / canyon gust bursts
    dur = float(times[-1])
    if g_rate > 0.0 and g_max > 0.0:
        t_event = float(rng.exponential(1.0 / g_rate))
        while t_event + 0.8 < dur:
            gust_dur = float(rng.uniform(0.9, min(2.8, dur - t_event)))
            mask = (times >= t_event) & (times <= t_event + gust_dur)
            u = (times[mask] - t_event) / gust_dur
            gust_shape = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
            direction = rng.normal(size=3)
            direction[2] *= 1.5  # vertical updraft/downdraft dominance
            direction /= max(float(np.linalg.norm(direction)), 1e-9)
            mag = float(rng.uniform(0.45, 1.0)) * g_max
            lin_acc[mask] += (mag * gust_shape)[:, None] * direction[None, :]
            # Coupled roll and pitch gust disturbance rates
            ang_vel[mask, 0] += 0.14 * mag * direction[1] * np.sin(2.0 * np.pi * u)
            ang_vel[mask, 1] -= 0.11 * mag * direction[0] * np.sin(2.0 * np.pi * u)
            t_event += gust_dur + float(rng.exponential(1.0 / g_rate))

    return _integrate_kinematics(times, lin_acc, ang_vel)


def walking_gait_trajectory(
    duration: float,
    *,
    dt: float = 0.02,
    step_freq_hz: float = 1.85,
    vertical_amp: float = 1.6,
    lateral_amp: float = 0.65,
    fore_aft_amp: float = 0.55,
    heel_strike_amp: float = 0.85,
    sway_rate_amp: float = 0.14,
    seed: int = 0,
) -> MotionTrajectory:
    """Generate a bipedal walking 6-DOF upper-body/pelvis trajectory in FLU.

    Models vertical ``f_step`` bounce, mediolateral ``0.5 * f_step`` alternation,
    fore-aft propulsion harmonics, damped heel-strike transients, and cadence drift.
    """
    times = _validate_grid(duration, dt)
    f_step = _finite(step_freq_hz, "step_freq_hz")
    a_vert = _finite(vertical_amp, "vertical_amp")
    a_lat = _finite(lateral_amp, "lateral_amp")
    a_ap = _finite(fore_aft_amp, "fore_aft_amp")
    a_hs = _finite(heel_strike_amp, "heel_strike_amp")
    w_sway = _finite(sway_rate_amp, "sway_rate_amp")
    if f_step <= 0.0 or min(a_vert, a_lat, a_ap, a_hs, w_sway) < 0.0:
        raise ValueError("invalid walking gait trajectory parameters")

    rng = np.random.default_rng(seed)
    n = len(times)
    # Slight natural cadence drift around f_step
    freq_jitter = _gauss_markov(rng, n, dt, tau=2.5, sigma=0.03 * f_step)
    inst_freq = np.maximum(0.5 * f_step, f_step + freq_jitter)
    step_phase = 2.0 * np.pi * np.cumsum(inst_freq) * dt
    stride_phase = 0.5 * step_phase

    lin_acc = np.zeros((n, 3), dtype=np.float64)
    ang_vel = np.zeros((n, 3), dtype=np.float64)

    lin_acc[:, 0] = a_ap * np.sin(step_phase + 0.35)
    lin_acc[:, 1] = a_lat * np.sin(stride_phase)
    lin_acc[:, 2] = a_vert * np.cos(step_phase)

    # Damped high-frequency heel-strike transient at each step cycle boundary
    cycle_frac = np.mod(step_phase, 2.0 * np.pi) / (2.0 * np.pi * f_step)
    strike = (
        a_hs * np.exp(-cycle_frac / 0.035) * np.cos(2.0 * np.pi * 14.0 * cycle_frac)
    )
    # Subtract mean so net vertical velocity does not drift unboundedly
    lin_acc[:, 2] += strike - float(np.mean(strike))

    ang_vel[:, 0] = w_sway * np.cos(stride_phase)
    ang_vel[:, 1] = 0.75 * w_sway * np.sin(step_phase)
    ang_vel[:, 2] = 0.60 * w_sway * np.sin(stride_phase)

    return _integrate_kinematics(times, lin_acc, ang_vel)


def imu_trace_trajectory(
    times: Sequence[float] | NDArray[np.float64],
    lin_acc: Sequence[Sequence[float]] | NDArray[np.float64],
    ang_vel: Sequence[Sequence[float]] | NDArray[np.float64],
    *,
    remove_mean_acc: bool = False,
) -> MotionTrajectory:
    """Convert a 6-axis IMU trace ``(times, lin_acc, ang_vel)`` to a trajectory."""
    t_arr = np.asarray(times, dtype=np.float64)
    a_arr = np.asarray(lin_acc, dtype=np.float64).copy()
    w_arr = np.asarray(ang_vel, dtype=np.float64).copy()
    if t_arr.ndim != 1 or len(t_arr) < 2:
        raise ValueError("times must be 1D with at least two samples")
    if not np.isfinite(t_arr).all() or np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("times must be finite and strictly increasing")
    if a_arr.shape != (len(t_arr), 3) or not np.isfinite(a_arr).all():
        raise ValueError("lin_acc must be finite with shape (N, 3)")
    if w_arr.shape != (len(t_arr), 3) or not np.isfinite(w_arr).all():
        raise ValueError("ang_vel must be finite with shape (N, 3)")
    if remove_mean_acc:
        a_arr -= a_arr.mean(axis=0, keepdims=True)
    return _integrate_kinematics(t_arr, a_arr, w_arr)


def sample_trajectory(trajectory: MotionTrajectory, time: float) -> MotionSample:
    """Interpolate a ``MotionTrajectory`` at arbitrary simulation ``time`` [s]."""
    t = _finite(time, "time")
    t_clamped = float(np.clip(t, trajectory.times[0], trajectory.times[-1]))
    idx = int(np.searchsorted(trajectory.times, t_clamped, side="right")) - 1
    idx = max(0, min(idx, len(trajectory.times) - 2))
    t0 = float(trajectory.times[idx])
    t1 = float(trajectory.times[idx + 1])
    alpha = 0.0 if t1 <= t0 else (t_clamped - t0) / (t1 - t0)

    def _lerp(arr: NDArray[np.float64]) -> Vec3:
        v = (1.0 - alpha) * arr[idx] + alpha * arr[idx + 1]
        return cast(Vec3, tuple(float(x) for x in v))

    pose_near = trajectory.poses[idx if alpha < 0.5 else idx + 1]
    return MotionSample(
        time=t,
        pose=pose_near,
        lin_vel=_lerp(trajectory.lin_vel),
        lin_acc=_lerp(trajectory.lin_acc),
        ang_vel=_lerp(trajectory.ang_vel),
        ang_acc=_lerp(trajectory.ang_acc),
    )


def dalembert_body_wrenches(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sample: MotionSample,
    *,
    reference_point: Sequence[float] = (0.0, 0.0, 0.0),
    body_ids: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Compute D'Alembert wrenches ``(nbody, 6)`` for ``data.xfrc_applied``.

    Applies ``F_i = -m_i (a_0 + alpha x r_i + omega x (omega x r_i))`` at each
    selected body's centre of mass ``data.xipos[i]`` relative to ``reference_point``,
    plus the corresponding moment ``(data.xipos[i] - data.xpos[i]) x F_i`` about
    the body frame origin as expected by MuJoCo's ``data.xfrc_applied``.
    """
    ref = np.asarray(vec3(reference_point, "reference_point"), dtype=np.float64)
    a0 = np.asarray(sample.lin_acc, dtype=np.float64)
    omega = np.asarray(sample.ang_vel, dtype=np.float64)
    alpha = np.asarray(sample.ang_acc, dtype=np.float64)

    wrenches = np.zeros((model.nbody, 6), dtype=np.float64)
    ids = range(1, model.nbody) if body_ids is None else body_ids
    for b_id in ids:
        if b_id <= 0 or b_id >= model.nbody:
            continue
        mass = float(model.body_mass[b_id])
        if mass <= 0.0:
            continue
        com = data.xipos[b_id]
        r = com - ref
        acc_apparent = a0 + np.cross(alpha, r) + np.cross(omega, np.cross(omega, r))
        force = -mass * acc_apparent
        lever = com - data.xpos[b_id]
        torque = np.cross(lever, force)
        wrenches[b_id, :3] = force
        wrenches[b_id, 3:] = torque
    return wrenches
