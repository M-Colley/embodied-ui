"""Physical user interfaces for simulated bodies, bridged to game engines.

Devices (buttons, switches, knobs, sliders, levers, pedals, steering wheels,
joysticks, touch surfaces, screens, lamps, speakers, vibrotactors and
engine-driven props) are compiled into any MuJoCo model, operated through
contact by a simulated body, and routed in lockstep to Unity, CARLA or any
engine speaking the ``embodied-ui/1`` protocol.
"""

from .dataset_etl import (
    ingest_evtol_flight_telemetry,
    ingest_opensim_walking_mot,
    ingest_shl_imu_motion,
    ingest_waymo_vehicle_trajectory,
)
from .devices import (
    DEVICE_TYPES,
    Control,
    Device,
    Indicator,
    Joystick,
    Knob,
    Lever,
    Pedal,
    Prop,
    PushButton,
    Screen,
    Slider,
    Speaker,
    SteeringWheel,
    ToggleSwitch,
    TouchSurface,
    Vibrotactor,
    register,
)
from .disturbances import (
    aerial_cruise_trajectory,
    dalembert_body_wrenches,
    ground_maneuver_trajectory,
    imu_trace_trajectory,
    sample_trajectory,
    walking_gait_trajectory,
)
from .frames import (
    CARLA,
    FLU,
    FRAMES,
    GLTF,
    MYOSUITE_SEATED,
    UNITY,
    UNREAL,
    Frame,
    Pose,
)
from .geometry import Box, Capsule, Cylinder, Mesh, Part, Sphere
from .interface import Contacts, Interface
from .layout import PanelLayout, panel_pose
from .logic import Event, Interlock
from .mechanics import Axis, Detents, ForceCurve, Servo
from .motion import (
    MotionSample,
    MotionTrajectory,
    extract_motion_sample,
    extract_motion_trajectory,
)
from .optimization import (
    DEFAULT_ERGONOMIC_OBJECTIVES,
    ErgonomicRolloutMetrics,
    LayoutCandidate,
    LayoutOptimizationHarness,
    LayoutSpace,
    ObjectiveBound,
    ParameterBound,
)
from .runtime import InterfaceRuntime, Reading, merge_readings
from .spatial import (
    AnchorMode,
    BoundaryEvaluation,
    BoundaryTracker,
    HalfSpaceWall,
    SpatialAnchorConfig,
    SpatialAnchorController,
    WorkspaceBoundary,
)
from .trace import TraceRecorder
from .turbulence import (
    DiscreteGustEvent,
    TurbulenceSeverity,
    TurbulenceSpec,
    dryden_turbulence_trajectory,
    inject_urban_canyon_gusts,
    von_karman_turbulence_trajectory,
)

__version__ = "0.1.0"

__all__ = [
    "Axis",
    "AnchorMode",
    "BoundaryEvaluation",
    "BoundaryTracker",
    "Box",
    "CARLA",
    "Capsule",
    "Contacts",
    "Control",
    "Cylinder",
    "DEFAULT_ERGONOMIC_OBJECTIVES",
    "DEVICE_TYPES",
    "Detents",
    "Device",
    "DiscreteGustEvent",
    "ErgonomicRolloutMetrics",
    "Event",
    "FLU",
    "FRAMES",
    "ForceCurve",
    "Frame",
    "GLTF",
    "HalfSpaceWall",
    "Indicator",
    "Interface",
    "InterfaceRuntime",
    "Interlock",
    "Joystick",
    "Knob",
    "LayoutCandidate",
    "LayoutOptimizationHarness",
    "LayoutSpace",
    "Lever",
    "MYOSUITE_SEATED",
    "Mesh",
    "MotionSample",
    "MotionTrajectory",
    "ObjectiveBound",
    "PanelLayout",
    "ParameterBound",
    "Part",
    "Pedal",
    "Pose",
    "Prop",
    "PushButton",
    "Reading",
    "Screen",
    "Servo",
    "Slider",
    "SpatialAnchorConfig",
    "SpatialAnchorController",
    "Speaker",
    "Sphere",
    "SteeringWheel",
    "ToggleSwitch",
    "TouchSurface",
    "TraceRecorder",
    "TurbulenceSeverity",
    "TurbulenceSpec",
    "UNITY",
    "UNREAL",
    "Vibrotactor",
    "WorkspaceBoundary",
    "aerial_cruise_trajectory",
    "dalembert_body_wrenches",
    "dryden_turbulence_trajectory",
    "extract_motion_sample",
    "extract_motion_trajectory",
    "ground_maneuver_trajectory",
    "imu_trace_trajectory",
    "ingest_evtol_flight_telemetry",
    "ingest_opensim_walking_mot",
    "ingest_shl_imu_motion",
    "ingest_waymo_vehicle_trajectory",
    "inject_urban_canyon_gusts",
    "merge_readings",
    "panel_pose",
    "register",
    "sample_trajectory",
    "von_karman_turbulence_trajectory",
    "walking_gait_trajectory",
]
