"""Dynamic reference-frame UI anchoring and physical enclosure boundary cues."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import mujoco
import numpy as np
from numpy.typing import NDArray

from .frames import FLU, Frame, Pose, Quat, Vec3, _finite, frame, vec3
from .layout import panel_pose

AnchorMode = Literal[
    "world_locked",
    "mount_locked",
    "head_referenced",
    "lazy_follow",
]

_VALID_ANCHOR_MODES: frozenset[str] = frozenset(
    {"world_locked", "mount_locked", "head_referenced", "lazy_follow"}
)


def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _angle_diff(target: float, current: float) -> float:
    return _wrap_pi(target - current)


def _flu_yaw_pitch(rot: NDArray[np.float64]) -> tuple[float, float]:
    """Extract forward-axis azimuth (yaw) and elevation (pitch) in FLU."""
    fwd = rot[:, 0]
    yaw = math.atan2(float(fwd[1]), float(fwd[0]))
    horiz = math.hypot(float(fwd[0]), float(fwd[1]))
    pitch = math.atan2(float(fwd[2]), max(horiz, 1e-12))
    return yaw, pitch


def _slerp_quat(q0: Quat, q1: Quat, alpha: float) -> Quat:
    if alpha <= 0.0:
        return q0
    if alpha >= 1.0:
        return q1
    a = np.asarray(q0, dtype=float)
    b = np.asarray(q1, dtype=float)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        interp = (1.0 - alpha) * a + alpha * b
        interp /= np.linalg.norm(interp)
        return cast(Quat, tuple(float(v) for v in interp))
    theta0 = math.acos(min(1.0, max(-1.0, dot)))
    theta = theta0 * alpha
    sin_theta = math.sin(theta)
    sin_theta0 = math.sin(theta0)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta0
    s1 = sin_theta / sin_theta0
    interp = s0 * a + s1 * b
    interp /= np.linalg.norm(interp)
    return cast(Quat, tuple(float(v) for v in interp))


def _horizon_level_pose(mount_pose: Pose, host: Frame) -> Pose:
    """Project ``mount_pose`` onto a gravity-level yaw-only frame in ``host``."""
    mount_flu = host.pose_to(FLU, mount_pose)
    yaw, _ = _flu_yaw_pitch(mount_flu.rotation())
    cy, sy = math.cos(yaw), math.sin(yaw)
    rot_flu = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    leveled_flu = Pose.from_matrix(rot_flu, mount_flu.pos)
    return FLU.pose_to(host, leveled_flu)


@dataclass(frozen=True)
class SpatialAnchorConfig:
    """Behavioral rules mapping platform and head poses to a UI panel pose.

    Args:
        mode: Reference-frame tracking mode.
        distance: Radial distance from the anchor origin to the panel [m].
        azimuth_offset: Baseline horizontal angle offset [rad] (+left in FLU).
        elevation_offset: Baseline vertical angle offset [rad] (+up in FLU).
        tilt: Panel recline angle [rad].
        roll: In-plane panel roll angle [rad].
        yaw_gain: Multiplier applied to head yaw relative to the mount frame.
        pitch_gain: Multiplier applied to head pitch relative to the mount frame.
        deadzone_rad: Angular deadzone [rad] before ``lazy_follow`` updates angles.
        smoothing_tau_s: First-order exponential smoothing time constant [s].
        horizon_stabilize: Cancel mount pitch and roll so the panel stays horizon-level.
    """

    mode: AnchorMode = "mount_locked"
    distance: float = 0.55
    azimuth_offset: float = 0.0
    elevation_offset: float = 0.0
    tilt: float = 0.0
    roll: float = 0.0
    yaw_gain: float = 1.0
    pitch_gain: float = 1.0
    deadzone_rad: float = 0.08
    smoothing_tau_s: float = 0.15
    horizon_stabilize: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _VALID_ANCHOR_MODES:
            raise ValueError(f"Unknown anchor mode {self.mode!r}")
        d = _finite(self.distance, "distance")
        if d <= 0.0:
            raise ValueError("distance must be positive")
        dz = _finite(self.deadzone_rad, "deadzone_rad")
        if dz < 0.0:
            raise ValueError("deadzone_rad must be non-negative")
        tau = _finite(self.smoothing_tau_s, "smoothing_tau_s")
        if tau < 0.0:
            raise ValueError("smoothing_tau_s must be non-negative")
        for label in (
            "azimuth_offset",
            "elevation_offset",
            "tilt",
            "roll",
            "yaw_gain",
            "pitch_gain",
        ):
            _finite(getattr(self, label), label)


class SpatialAnchorController:
    """Stateful spatial UI anchor updating panel poses across simulation steps."""

    def __init__(
        self,
        config: SpatialAnchorConfig = SpatialAnchorConfig(),
        *,
        local_anchor: Sequence[float] = (0.0, 0.0, 0.0),
        host_frame: Frame | str = FLU,
    ) -> None:
        self.config = config
        self.host_frame = frame(host_frame)
        if not self.host_frame.right_handed:
            raise ValueError("host_frame must be right-handed")
        self.local_anchor = vec3(local_anchor, "local_anchor")
        self._world_locked_pose: Pose | None = None
        self._lazy_yaw: float = 0.0
        self._lazy_pitch: float = 0.0
        self._current_pose: Pose | None = None

    @property
    def current_pose(self) -> Pose:
        if self._current_pose is None:
            raise RuntimeError("Call reset() before reading current_pose")
        return self._current_pose

    def _base_frame(self, mount_pose: Pose) -> Pose:
        if self.config.horizon_stabilize:
            return _horizon_level_pose(mount_pose, self.host_frame)
        return mount_pose

    def _target_pose(self, mount_pose: Pose, head_pose: Pose | None) -> Pose:
        cfg = self.config
        if cfg.mode == "world_locked":
            if self._world_locked_pose is None:
                base = self._base_frame(mount_pose)
                local_panel = panel_pose(
                    self.local_anchor,
                    distance=cfg.distance,
                    azimuth=cfg.azimuth_offset,
                    elevation=cfg.elevation_offset,
                    tilt=cfg.tilt,
                    roll=cfg.roll,
                    host_frame=self.host_frame,
                )
                self._world_locked_pose = base * local_panel
            return self._world_locked_pose

        base = self._base_frame(mount_pose)
        if cfg.mode == "mount_locked" or head_pose is None:
            local_panel = panel_pose(
                self.local_anchor,
                distance=cfg.distance,
                azimuth=cfg.azimuth_offset,
                elevation=cfg.elevation_offset,
                tilt=cfg.tilt,
                roll=cfg.roll,
                host_frame=self.host_frame,
            )
            return base * local_panel

        rel_head = base.inverse() * head_pose
        rel_head_flu = self.host_frame.pose_to(FLU, rel_head)
        head_yaw, head_pitch = _flu_yaw_pitch(rel_head_flu.rotation())
        scaled_yaw = cfg.yaw_gain * head_yaw
        scaled_pitch = cfg.pitch_gain * head_pitch

        if cfg.mode == "lazy_follow":
            dyaw = _angle_diff(scaled_yaw, self._lazy_yaw)
            dpitch = scaled_pitch - self._lazy_pitch
            err = math.hypot(dyaw, dpitch)
            if err > cfg.deadzone_rad and err > 1e-12:
                step_scale = (err - cfg.deadzone_rad) / err
                self._lazy_yaw = _wrap_pi(self._lazy_yaw + step_scale * dyaw)
                self._lazy_pitch = max(
                    -0.45 * math.pi,
                    min(0.45 * math.pi, self._lazy_pitch + step_scale * dpitch),
                )
            az = cfg.azimuth_offset + self._lazy_yaw
            el = max(
                -0.45 * math.pi,
                min(0.45 * math.pi, cfg.elevation_offset + self._lazy_pitch),
            )
        else:
            az = cfg.azimuth_offset + scaled_yaw
            el = max(
                -0.45 * math.pi,
                min(0.45 * math.pi, cfg.elevation_offset + scaled_pitch),
            )

        local_panel = panel_pose(
            rel_head.pos,
            distance=cfg.distance,
            azimuth=az,
            elevation=el,
            tilt=cfg.tilt,
            roll=cfg.roll,
            host_frame=self.host_frame,
        )
        return base * local_panel

    def reset(
        self,
        *,
        mount_pose: Pose = Pose(),
        head_pose: Pose | None = None,
    ) -> Pose:
        """Initialize anchor state at episode reset without lag transient."""
        self._world_locked_pose = None
        self._lazy_yaw = 0.0
        self._lazy_pitch = 0.0
        if head_pose is not None and self.config.mode in {
            "head_referenced",
            "lazy_follow",
        }:
            base = self._base_frame(mount_pose)
            rel_head_flu = self.host_frame.pose_to(FLU, base.inverse() * head_pose)
            hy, hp = _flu_yaw_pitch(rel_head_flu.rotation())
            self._lazy_yaw = self.config.yaw_gain * hy
            self._lazy_pitch = self.config.pitch_gain * hp
        target = self._target_pose(mount_pose, head_pose)
        self._current_pose = target
        return target

    def step(
        self,
        dt: float,
        *,
        mount_pose: Pose = Pose(),
        head_pose: Pose | None = None,
    ) -> Pose:
        """Advance anchor pose by ``dt`` seconds."""
        step_dt = _finite(dt, "dt")
        if step_dt <= 0.0:
            raise ValueError("dt must be positive")
        if self._current_pose is None:
            return self.reset(mount_pose=mount_pose, head_pose=head_pose)

        target = self._target_pose(mount_pose, head_pose)
        tau = self.config.smoothing_tau_s
        if tau <= 0.0:
            self._current_pose = target
            return target

        alpha = 1.0 - math.exp(-step_dt / tau)
        p0 = np.asarray(self._current_pose.pos, dtype=float)
        p1 = np.asarray(target.pos, dtype=float)
        pos_smooth = cast(
            Vec3, tuple(float(v) for v in ((1.0 - alpha) * p0 + alpha * p1))
        )
        quat_smooth = _slerp_quat(self._current_pose.quat, target.quat, alpha)
        self._current_pose = Pose(pos_smooth, quat_smooth)
        return self._current_pose

    @staticmethod
    def write_mocap(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        body_name: str,
        pose: Pose,
    ) -> None:
        """Write ``pose`` directly into ``data.mocap_pos`` and ``data.mocap_quat``."""
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Unknown MuJoCo body {body_name!r}")
        mocap_id = int(model.body_mocapid[body_id])
        if mocap_id < 0:
            raise ValueError(f"Body {body_name!r} is not declared with mocap=true")
        data.mocap_pos[mocap_id] = pose.pos
        data.mocap_quat[mocap_id] = pose.quat


@dataclass(frozen=True)
class HalfSpaceWall:
    """Inward half-space boundary plane ``inward_normal . (x - point) >= 0``."""

    name: str
    inward_normal: Vec3
    point: Vec3

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("HalfSpaceWall.name must be non-empty")
        n = np.asarray(vec3(self.inward_normal, "inward_normal"), dtype=float)
        norm = float(np.linalg.norm(n))
        if norm <= 1e-12:
            raise ValueError("inward_normal must be non-zero")
        n_unit = cast(Vec3, tuple(float(v) for v in (n / norm)))
        object.__setattr__(self, "inward_normal", n_unit)
        object.__setattr__(self, "point", vec3(self.point, "point"))

    def clearance(self, pos: Sequence[float], radius: float = 0.0) -> float:
        """Signed clearance [m]; negative values indicate wall penetration."""
        r = _finite(radius, "radius")
        if r < 0.0:
            raise ValueError("radius must be non-negative")
        x = np.asarray(vec3(pos, "pos"), dtype=float)
        n = np.asarray(self.inward_normal, dtype=float)
        p0 = np.asarray(self.point, dtype=float)
        return float(np.dot(n, x - p0) - r)


@dataclass(frozen=True)
class BoundaryEvaluation:
    """Instantaneous spatial clearance and boundary warning state."""

    min_clearance: float
    nearest_wall: str
    nearest_effector: str
    warning_level: float
    violated: bool
    reach_exceedance: float
    effector_clearances: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkspaceBoundary:
    """Convex physical enclosure walls and optional reach-envelope sphere."""

    walls: tuple[HalfSpaceWall, ...]
    warning_margin: float = 0.08
    shoulder_anchor: Vec3 | None = None
    max_reach: float | None = None

    def __post_init__(self) -> None:
        if not self.walls:
            raise ValueError("WorkspaceBoundary requires at least one HalfSpaceWall")
        wm = _finite(self.warning_margin, "warning_margin")
        if wm <= 0.0:
            raise ValueError("warning_margin must be positive")
        object.__setattr__(self, "warning_margin", wm)
        if self.shoulder_anchor is not None:
            object.__setattr__(
                self, "shoulder_anchor", vec3(self.shoulder_anchor, "shoulder_anchor")
            )
        if self.max_reach is not None:
            mr = _finite(self.max_reach, "max_reach")
            if mr <= 0.0:
                raise ValueError("max_reach must be positive")
            if self.shoulder_anchor is None:
                raise ValueError("shoulder_anchor is required when max_reach is set")
            object.__setattr__(self, "max_reach", mr)

    @classmethod
    def from_box(
        cls,
        center: Sequence[float],
        half_extents: Sequence[float],
        *,
        pose: Pose | None = None,
        warning_margin: float = 0.08,
        shoulder_anchor: Sequence[float] | None = None,
        max_reach: float | None = None,
    ) -> WorkspaceBoundary:
        """Build a 6-wall enclosure box at ``center`` (optionally rotated)."""
        c_vec = vec3(center, "center")
        hx, hy, hz = vec3(half_extents, "half_extents")
        if hx <= 0.0 or hy <= 0.0 or hz <= 0.0:
            raise ValueError("half_extents must all be positive")
        rot = np.eye(3, dtype=np.float64) if pose is None else pose.rotation()
        origin = (
            np.asarray(c_vec, dtype=np.float64) if pose is None else pose.apply(c_vec)
        )
        specs = (
            ("front", -rot[:, 0], origin + hx * rot[:, 0]),
            ("back", rot[:, 0], origin - hx * rot[:, 0]),
            ("left", -rot[:, 1], origin + hy * rot[:, 1]),
            ("right", rot[:, 1], origin - hy * rot[:, 1]),
            ("ceiling", -rot[:, 2], origin + hz * rot[:, 2]),
            ("floor", rot[:, 2], origin - hz * rot[:, 2]),
        )
        walls = tuple(
            HalfSpaceWall(
                name=name,
                inward_normal=cast(Vec3, tuple(float(v) for v in normal)),
                point=cast(Vec3, tuple(float(v) for v in pt)),
            )
            for name, normal, pt in specs
        )
        return cls(
            walls=walls,
            warning_margin=warning_margin,
            shoulder_anchor=None
            if shoulder_anchor is None
            else vec3(shoulder_anchor, "shoulder_anchor"),
            max_reach=max_reach,
        )

    def evaluate(
        self,
        effectors: Mapping[str, Sequence[float]],
        *,
        radii: Mapping[str, float] | float = 0.0,
    ) -> BoundaryEvaluation:
        """Evaluate wall clearance, warning ``[0, 1]``, and reach exceedance."""
        if not effectors:
            raise ValueError("effectors mapping must be non-empty")

        min_clear = math.inf
        nearest_wall = self.walls[0].name
        nearest_eff = next(iter(effectors))
        per_eff: dict[str, float] = {}
        max_exceed = 0.0
        shoulder = (
            None
            if self.shoulder_anchor is None
            else np.asarray(self.shoulder_anchor, dtype=float)
        )

        for eff_name, raw_pos in effectors.items():
            pos = vec3(raw_pos, eff_name)
            rad = (
                float(radii.get(eff_name, 0.0))
                if isinstance(radii, Mapping)
                else float(radii)
            )
            eff_min = math.inf
            for wall in self.walls:
                c = wall.clearance(pos, radius=rad)
                if c < eff_min:
                    eff_min = c
                if c < min_clear:
                    min_clear = c
                    nearest_wall = wall.name
                    nearest_eff = eff_name
            per_eff[eff_name] = eff_min

            if shoulder is not None and self.max_reach is not None:
                dist = float(np.linalg.norm(np.asarray(pos, dtype=float) - shoulder))
                max_exceed = max(max_exceed, dist - self.max_reach)

        if min_clear >= self.warning_margin:
            warning = 0.0
        elif min_clear <= 0.0:
            warning = 1.0
        else:
            warning = 1.0 - (min_clear / self.warning_margin)

        return BoundaryEvaluation(
            min_clearance=float(min_clear),
            nearest_wall=nearest_wall,
            nearest_effector=nearest_eff,
            warning_level=float(warning),
            violated=bool(min_clear < 0.0),
            reach_exceedance=float(max_exceed),
            effector_clearances=per_eff,
        )


class BoundaryTracker:
    """Episode accumulator for boundary contacts and reach-envelope exceedances."""

    def __init__(self, boundary: WorkspaceBoundary) -> None:
        self.boundary = boundary
        self.reset()

    def reset(self) -> None:
        self.steps: int = 0
        self.violation_steps: int = 0
        self.reach_violation_steps: int = 0
        self.min_clearance: float = math.inf
        self.max_penetration: float = 0.0
        self.max_reach_exceedance: float = 0.0
        self._warning_sum: float = 0.0

    def record(
        self,
        effectors: Mapping[str, Sequence[float]],
        *,
        radii: Mapping[str, float] | float = 0.0,
    ) -> BoundaryEvaluation:
        ev = self.boundary.evaluate(effectors, radii=radii)
        self.steps += 1
        if ev.violated:
            self.violation_steps += 1
            self.max_penetration = max(self.max_penetration, -ev.min_clearance)
        if ev.reach_exceedance > 0.0:
            self.reach_violation_steps += 1
            self.max_reach_exceedance = max(
                self.max_reach_exceedance, ev.reach_exceedance
            )
        self.min_clearance = min(self.min_clearance, ev.min_clearance)
        self._warning_sum += ev.warning_level
        return ev

    def summary(self) -> dict[str, float]:
        denom = max(self.steps, 1)
        return {
            "steps": float(self.steps),
            "violation_fraction": self.violation_steps / denom,
            "reach_violation_fraction": self.reach_violation_steps / denom,
            "min_clearance_m": 0.0
            if not math.isfinite(self.min_clearance)
            else self.min_clearance,
            "max_penetration_m": self.max_penetration,
            "max_reach_exceedance_m": self.max_reach_exceedance,
            "mean_warning_level": self._warning_sum / denom,
        }
