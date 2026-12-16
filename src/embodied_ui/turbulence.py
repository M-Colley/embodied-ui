"""MIL-F-8785C Dryden, von Karman, and discrete ``1 - cos`` gust turbulence."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .disturbances import _integrate_kinematics, _validate_grid
from .frames import _finite
from .motion import MotionTrajectory

TurbulenceSeverity = Literal["light", "moderate", "severe"]


@dataclass(frozen=True)
class TurbulenceSpec:
    """Low-altitude atmospheric turbulence parameters per MIL-HDBK-1797."""

    airspeed_mps: float = 35.0
    altitude_m: float = 150.0
    sigma_u_mps: float = 1.5
    sigma_v_mps: float = 1.5
    sigma_w_mps: float = 1.2
    wingspan_m: float = 12.0
    aero_coupling_s: float = 1.2

    def __post_init__(self) -> None:
        for name in (
            "airspeed_mps",
            "altitude_m",
            "wingspan_m",
            "aero_coupling_s",
        ):
            val = _finite(getattr(self, name), name)
            if val <= 0.0:
                raise ValueError(f"{name} must be positive, got {val}")
        for name in ("sigma_u_mps", "sigma_v_mps", "sigma_w_mps"):
            val = _finite(getattr(self, name), name)
            if val < 0.0:
                raise ValueError(f"{name} must be non-negative, got {val}")

    @property
    def scale_lengths_m(self) -> tuple[float, float, float]:
        """Low-altitude MIL-HDBK-1797 scale lengths ``(L_u, L_v, L_w)`` [m]."""
        h_ft = max(self.altitude_m * 3.28084, 10.0)
        lw_ft = h_ft
        lu_ft = h_ft / ((0.177 + 0.000823 * h_ft) ** 1.2)
        ft_to_m = 0.3048
        return (lu_ft * ft_to_m, lu_ft * ft_to_m, lw_ft * ft_to_m)

    @classmethod
    def from_severity(
        cls,
        severity: TurbulenceSeverity = "moderate",
        *,
        airspeed_mps: float = 35.0,
        altitude_m: float = 150.0,
        wingspan_m: float = 12.0,
    ) -> TurbulenceSpec:
        """Construct MIL-HDBK-1797 low-altitude turbulence from severity level."""
        w20_mps = {"light": 7.7, "moderate": 15.4, "severe": 23.1}.get(severity)
        if w20_mps is None:
            msg = f"Unknown severity {severity!r}"
            raise ValueError(msg)
        h_ft = max(altitude_m * 3.28084, 10.0)
        sigma_w = 0.1 * w20_mps
        ratio = 1.0 / ((0.177 + 0.000823 * h_ft) ** 0.4)
        sigma_uv = sigma_w * ratio
        return cls(
            airspeed_mps=airspeed_mps,
            altitude_m=altitude_m,
            sigma_u_mps=sigma_uv,
            sigma_v_mps=sigma_uv,
            sigma_w_mps=sigma_w,
            wingspan_m=wingspan_m,
        )


def _dryden_second_order_axis(
    rng: np.random.Generator,
    n: int,
    dt: float,
    airspeed: float,
    scale_len: float,
    sigma: float,
) -> NDArray[np.float64]:
    """Simulate MIL-F-8785C transverse Dryden second-order forming filter."""
    if sigma <= 0.0:
        return np.zeros(n, dtype=np.float64)
    tau = max(scale_len / airspeed, 2.0 * dt)
    gain = sigma * math.sqrt(tau / math.pi)
    out = np.zeros(n, dtype=np.float64)
    x1 = 0.0
    x2 = 0.0
    inv_tau = 1.0 / tau
    inv_tau2 = inv_tau * inv_tau
    sqrt3_tau = math.sqrt(3.0) * tau
    noise_std = 1.0 / math.sqrt(dt)
    shocks = rng.normal(0.0, noise_std, size=n)
    out_scale = gain * math.sqrt(2.0 * math.pi)
    n_sub = max(1, int(math.ceil(dt / (0.1 * tau))))
    h = dt / float(n_sub)

    for k in range(n):
        w = float(shocks[k])
        for _ in range(n_sub):
            dx1 = x2
            dx2 = -inv_tau2 * x1 - 2.0 * inv_tau * x2 + inv_tau2 * w
            x1 += h * dx1
            x2 += h * dx2
        out[k] = out_scale * (x1 + sqrt3_tau * x2)

    emp_std = float(np.std(out))
    if emp_std > 1e-9:
        out *= sigma / emp_std
    return out


def _gust_velocities_to_cabin_kinematics(
    times: NDArray[np.float64],
    ug: NDArray[np.float64],
    vg: NDArray[np.float64],
    wg: NDArray[np.float64],
    spec: TurbulenceSpec,
) -> MotionTrajectory:
    """Couple 3D gust velocities into 6-DoF FLU cabin accelerations and rates."""
    tau_aero = spec.aero_coupling_s
    du = np.gradient(ug, times)
    dv = np.gradient(vg, times)
    dw = np.gradient(wg, times)
    lin_acc = np.column_stack(
        [
            ug / tau_aero + 0.25 * du,
            vg / tau_aero + 0.25 * dv,
            wg / (0.75 * tau_aero) + 0.30 * dw,
        ]
    )

    b = spec.wingspan_m
    v_air = spec.airspeed_mps
    dt_val = float(times[1] - times[0])
    tau_rot = max((4.0 * b) / (math.pi * v_air), dt_val * 2.0)
    alpha = dt_val / (tau_rot + dt_val)

    raw_p = (wg / max(b, 1.0)) * 0.65
    raw_q = -(dw / max(v_air, 1.0))
    raw_r = dv / max(v_air, 1.0)
    ang_vel = np.zeros((len(times), 3), dtype=np.float64)
    raw_mat = np.column_stack([raw_p, raw_q, raw_r])
    for k in range(1, len(times)):
        ang_vel[k] = (1.0 - alpha) * ang_vel[k - 1] + alpha * raw_mat[k]

    return _integrate_kinematics(times, lin_acc, ang_vel)


def dryden_turbulence_trajectory(
    duration: float,
    *,
    dt: float = 0.01,
    spec: TurbulenceSpec | None = None,
    seed: int = 0,
) -> MotionTrajectory:
    """Generate a 6-DoF FLU trajectory from MIL-F-8785C Dryden turbulence."""
    times = _validate_grid(duration, dt)
    cfg = spec or TurbulenceSpec()
    rng = np.random.default_rng(int(seed))
    lu, lv, lw = cfg.scale_lengths_m
    n = len(times)

    if cfg.sigma_u_mps > 0.0:
        tau_u = max(lu / cfg.airspeed_mps, 2.0 * dt)
        phi = math.exp(-dt / tau_u)
        scale = cfg.sigma_u_mps * math.sqrt(max(0.0, 1.0 - phi * phi))
        ug = np.zeros(n, dtype=np.float64)
        ug[0] = float(rng.normal(0.0, cfg.sigma_u_mps))
        shocks = rng.normal(0.0, 1.0, size=n - 1)
        for k in range(1, n):
            ug[k] = phi * ug[k - 1] + scale * float(shocks[k - 1])
    else:
        ug = np.zeros(n, dtype=np.float64)

    vg = _dryden_second_order_axis(rng, n, dt, cfg.airspeed_mps, lv, cfg.sigma_v_mps)
    wg = _dryden_second_order_axis(rng, n, dt, cfg.airspeed_mps, lw, cfg.sigma_w_mps)
    return _gust_velocities_to_cabin_kinematics(times, ug, vg, wg, cfg)


def _synthesize_psd_series(
    rng: np.random.Generator,
    n: int,
    dt: float,
    psd_omega_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    airspeed: float,
    target_sigma: float,
) -> NDArray[np.float64]:
    if target_sigma <= 0.0:
        return np.zeros(n, dtype=np.float64)
    freqs_hz = np.asarray(np.fft.rfftfreq(n, d=dt), dtype=np.float64)
    omega_spatial = (2.0 * math.pi * freqs_hz) / airspeed
    s_f = (2.0 * math.pi / airspeed) * psd_omega_fn(omega_spatial)
    s_f[0] = 0.0
    df = 1.0 / (n * dt)
    amps = np.sqrt(np.maximum(0.5 * s_f * df, 0.0)) * n
    phases = rng.uniform(0.0, 2.0 * math.pi, size=len(freqs_hz))
    spectrum = amps * (np.cos(phases) + 1j * np.sin(phases))
    series = np.fft.irfft(spectrum, n=n).astype(np.float64)
    std = float(np.std(series))
    if std > 1e-9:
        series *= target_sigma / std
    return series


def von_karman_turbulence_trajectory(
    duration: float,
    *,
    dt: float = 0.01,
    spec: TurbulenceSpec | None = None,
    seed: int = 0,
) -> MotionTrajectory:
    """Generate a 6-DoF FLU trajectory from MIL-HDBK-1797 von Karman PSDs."""
    times = _validate_grid(duration, dt)
    cfg = spec or TurbulenceSpec()
    rng = np.random.default_rng(int(seed))
    lu, lv, lw = cfg.scale_lengths_m
    n = len(times)

    ug = _synthesize_psd_series(
        rng,
        n,
        dt,
        lambda om: (
            (cfg.sigma_u_mps**2)
            * (2.0 * lu / math.pi)
            / ((1.0 + (1.339 * lu * om) ** 2) ** (5.0 / 6.0))
        ),
        cfg.airspeed_mps,
        cfg.sigma_u_mps,
    )
    vg = _synthesize_psd_series(
        rng,
        n,
        dt,
        lambda om: (
            (cfg.sigma_v_mps**2)
            * (lv / math.pi)
            * (1.0 + (8.0 / 3.0) * ((1.339 * lv * om) ** 2))
            / ((1.0 + (1.339 * lv * om) ** 2) ** (11.0 / 6.0))
        ),
        cfg.airspeed_mps,
        cfg.sigma_v_mps,
    )
    wg = _synthesize_psd_series(
        rng,
        n,
        dt,
        lambda om: (
            (cfg.sigma_w_mps**2)
            * (lw / math.pi)
            * (1.0 + (8.0 / 3.0) * ((1.339 * lw * om) ** 2))
            / ((1.0 + (1.339 * lw * om) ** 2) ** (11.0 / 6.0))
        ),
        cfg.airspeed_mps,
        cfg.sigma_w_mps,
    )
    return _gust_velocities_to_cabin_kinematics(times, ug, vg, wg, cfg)


@dataclass(frozen=True)
class DiscreteGustEvent:
    """One MIL-HDBK-1797 ``1 - cos`` discrete wind-shear or thermal gust pulse."""

    onset_s: float
    duration_s: float
    peak_lin_acc_flu: tuple[float, float, float]
    peak_ang_vel_flu: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if _finite(self.onset_s, "onset_s") < 0.0:
            raise ValueError("onset_s must be non-negative")
        if _finite(self.duration_s, "duration_s") <= 0.0:
            raise ValueError("duration_s must be positive")


def inject_urban_canyon_gusts(
    base_trajectory: MotionTrajectory,
    events: Sequence[DiscreteGustEvent] | None = None,
    *,
    n_random_gusts: int = 3,
    peak_acc_mps2: float = 2.2,
    seed: int = 0,
) -> MotionTrajectory:
    """Superimpose discrete ``1 - cos`` gusts onto ``base_trajectory``."""
    times = base_trajectory.times
    total_dur = float(times[-1] - times[0])
    lin_acc = base_trajectory.lin_acc.copy()
    ang_vel = base_trajectory.ang_vel.copy()

    if events is None:
        if n_random_gusts < 0 or _finite(peak_acc_mps2, "peak_acc_mps2") < 0.0:
            raise ValueError("n_random_gusts and peak_acc_mps2 must be non-negative")
        rng = np.random.default_rng(int(seed))
        generated: list[DiscreteGustEvent] = []
        for _ in range(n_random_gusts):
            max_g_dur = min(2.2, max(0.7, 0.4 * total_dur))
            g_dur = float(rng.uniform(0.6, max_g_dur))
            onset = float(rng.uniform(0.0, max(0.01, total_dur - g_dur)))
            dir_vec = rng.normal(0.0, 1.0, size=3)
            dir_vec[2] *= 1.4
            norm = max(float(np.linalg.norm(dir_vec)), 1e-6)
            amp = float(rng.uniform(0.6, 1.0)) * peak_acc_mps2
            acc_peak = (
                float(amp * dir_vec[0] / norm),
                float(amp * dir_vec[1] / norm),
                float(amp * dir_vec[2] / norm),
            )
            omg_peak = (
                float(acc_peak[1] * 0.08),
                float(-acc_peak[2] * 0.06),
                float(acc_peak[1] * 0.04),
            )
            generated.append(
                DiscreteGustEvent(
                    onset_s=onset,
                    duration_s=g_dur,
                    peak_lin_acc_flu=acc_peak,
                    peak_ang_vel_flu=omg_peak,
                )
            )
        gust_list: Sequence[DiscreteGustEvent] = generated
    else:
        gust_list = events

    t_rel = times - float(times[0])
    for ev in gust_list:
        mask = (t_rel >= ev.onset_s) & (t_rel <= ev.onset_s + ev.duration_s)
        if not np.any(mask):
            continue
        phase = (t_rel[mask] - ev.onset_s) / ev.duration_s
        envelope = 0.5 * (1.0 - np.cos(2.0 * math.pi * phase))
        acc_vec = np.asarray(ev.peak_lin_acc_flu, dtype=np.float64)[None, :]
        omg_vec = np.asarray(ev.peak_ang_vel_flu, dtype=np.float64)[None, :]
        lin_acc[mask] += envelope[:, None] * acc_vec
        ang_vel[mask] += envelope[:, None] * omg_vec

    return _integrate_kinematics(times, lin_acc, ang_vel)
