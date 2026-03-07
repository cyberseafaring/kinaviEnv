"""Vessel-related modules for waterway environments.

This package provides:
- Ship dynamics models (kinematic, lag, Nomoto)
- Collision detection utilities
- Ship state and action definitions
"""

from .dynamics import (
    DynamicsParams,
    FirstOrderLagModel,
    KinematicModel,
    NomotoModel,
    SecondOrderNomotoModel,
    ShipDynamicsModel,
    ShipState,
    create_dynamics_model,
    get_available_models,
)

from .collision import (
    ShipDomain,
    DomainIntrusionResult,
    check_vessel_collision,
    check_boundary_collision,
    check_obstacle_collision,
    compute_min_distance,
    get_ship_domain,
    check_domain_intrusion,
    get_ship_corners,
)

__all__ = [
    # Dynamics
    "ShipState",
    "DynamicsParams",
    "ShipDynamicsModel",
    "KinematicModel",
    "FirstOrderLagModel",
    "NomotoModel",
    "SecondOrderNomotoModel",
    "create_dynamics_model",
    "get_available_models",
    # Collision
    "ShipDomain",
    "DomainIntrusionResult",
    "check_vessel_collision",
    "check_boundary_collision",
    "check_obstacle_collision",
    "compute_min_distance",
    "get_ship_domain",
    "check_domain_intrusion",
    "get_ship_corners",
]
