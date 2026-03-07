"""
Rule-based baseline policies for waterway navigation.

This module provides rule-based collision avoidance policies based on
COLREG (International Regulations for Preventing Collisions at Sea).

Key COLREG rules implemented:
- Rule 13: Overtaking - give way
- Rule 14: Head-on - both alter course to starboard
- Rule 15: Crossing - give way to vessel on starboard
- Rule 16: Action by give-way vessel - take early and substantial action
- Rule 17: Action by stand-on vessel - maintain course and speed

These policies serve as interpretable baselines for comparison with
learned policies.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from .adapters import BasePolicy


class EncounterType(Enum):
    """Type of maritime encounter."""

    NONE = "none"
    HEAD_ON = "head_on"
    CROSSING_GIVE_WAY = "crossing_give_way"  # Target on starboard
    CROSSING_STAND_ON = "crossing_stand_on"  # Target on port
    OVERTAKING = "overtaking"
    BEING_OVERTAKEN = "being_overtaken"


@dataclass
class EncounterInfo:
    """Information about an encounter with a target vessel."""

    target_id: int
    encounter_type: EncounterType
    relative_bearing: float  # radians, 0 = ahead
    distance: float  # meters
    cpa: float  # Closest Point of Approach (meters)
    tcpa: float  # Time to CPA (seconds)
    relative_velocity: np.ndarray  # [vx, vy]
    is_dangerous: bool  # CPA below safety threshold


class COLREGPolicy(BasePolicy):
    """Rule-based collision avoidance policy following COLREG rules.

    This policy implements basic COLREG rules for collision avoidance:
    - Detects encounter type (head-on, crossing, overtaking)
    - Determines if vessel is give-way or stand-on
    - Takes appropriate action (alter course or maintain)

    The policy prioritizes:
    1. Collision avoidance (if CPA is dangerous)
    2. Boundary avoidance (stay away from channel edges)
    3. Goal seeking (head toward goal)
    """

    # Safety thresholds
    DANGER_CPA = 50.0  # CPA below this triggers avoidance (meters)
    WARNING_CPA = 100.0  # CPA below this triggers caution
    BOUNDARY_DANGER = 30.0  # Distance to boundary triggers correction
    BOUNDARY_WARNING = 50.0

    # Action parameters
    AVOIDANCE_TURN_RATE = 0.08  # rad/s for avoidance maneuver
    COURSE_CORRECTION_RATE = 0.05  # rad/s for goal seeking
    BOUNDARY_TURN_RATE = 0.06  # rad/s for boundary avoidance

    # Encounter classification parameters
    HEAD_ON_ANGLE = np.radians(15)  # Within 15° of ahead
    OVERTAKING_ANGLE = np.radians(112.5)  # Beyond 112.5° from ahead

    def __init__(
        self,
        danger_cpa: float = DANGER_CPA,
        warning_cpa: float = WARNING_CPA,
        goal_weight: float = 0.3,
    ):
        """Initialize COLREG policy.

        Args:
            danger_cpa: CPA threshold for danger (meters)
            warning_cpa: CPA threshold for warning (meters)
            goal_weight: Weight for goal-seeking vs safety (0-1)
        """
        self.danger_cpa = danger_cpa
        self.warning_cpa = warning_cpa
        self.goal_weight = goal_weight

    @property
    def name(self) -> str:
        return "colreg"

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        """Predict action based on COLREG rules.

        Args:
            observation: 12-dim observation vector
                [0-1]: ego position (x, y)
                [2]: heading (rad)
                [3]: speed (m/s)
                [4-5]: goal relative (dx, dy)
                [6-7]: boundary distances (left, right)
                [8-11]: nearest target (rel_x, rel_y, rel_vx, rel_vy)

        Returns:
            Action [heading_rate, acceleration]
        """
        # Parse observation
        ego_pos = observation[0:2]
        ego_heading = observation[2]
        ego_speed = observation[3]
        goal_rel = observation[4:6]
        boundary_left = observation[6]
        boundary_right = observation[7]
        target_rel_pos = observation[8:10]
        target_rel_vel = observation[10:12]

        # Initialize action
        heading_rate = 0.0
        acceleration = 0.0

        # 1. Check for dangerous encounters
        target_dist = np.linalg.norm(target_rel_pos)
        has_target = target_dist > 0.1 and target_dist < 500

        if has_target:
            # Compute encounter information
            encounter = self._classify_encounter(
                target_rel_pos, target_rel_vel, ego_heading, ego_speed
            )

            if encounter.is_dangerous:
                # Take avoidance action based on encounter type
                heading_rate = self._get_avoidance_action(encounter, ego_heading)
                # Slow down during avoidance
                acceleration = -0.3
            elif encounter.cpa < self.warning_cpa:
                # Cautious action
                heading_rate = self._get_avoidance_action(encounter, ego_heading) * 0.5

        # 2. Check boundary proximity
        min_boundary = min(boundary_left, boundary_right)
        if min_boundary < self.BOUNDARY_DANGER:
            # Emergency boundary avoidance
            if boundary_left < boundary_right:
                # Too close to left, turn right (positive)
                heading_rate = self.BOUNDARY_TURN_RATE
            else:
                # Too close to right, turn left (negative)
                heading_rate = -self.BOUNDARY_TURN_RATE
        elif min_boundary < self.BOUNDARY_WARNING:
            # Gentle boundary correction
            correction = (self.BOUNDARY_WARNING - min_boundary) / self.BOUNDARY_WARNING
            if boundary_left < boundary_right:
                heading_rate += correction * self.BOUNDARY_TURN_RATE * 0.5
            else:
                heading_rate -= correction * self.BOUNDARY_TURN_RATE * 0.5

        # 3. Goal seeking (if no immediate danger)
        if abs(heading_rate) < 0.01:
            goal_heading = np.arctan2(goal_rel[1], goal_rel[0])
            heading_error = self._normalize_angle(goal_heading - ego_heading)
            heading_rate = np.clip(
                heading_error * self.goal_weight, -self.COURSE_CORRECTION_RATE, self.COURSE_CORRECTION_RATE
            )

        # 4. Speed control
        goal_dist = np.linalg.norm(goal_rel)
        if goal_dist > 100:
            # Speed up if far from goal and not avoiding
            if abs(heading_rate) < 0.02:
                acceleration = 0.3
        elif goal_dist < 100:
            # Slow down when approaching goal
            acceleration = -0.2

        # Clip to action bounds
        heading_rate = np.clip(heading_rate, -0.1, 0.1)
        acceleration = np.clip(acceleration, -1.0, 1.0)

        return np.array([heading_rate, acceleration], dtype=np.float32), None

    def _classify_encounter(
        self,
        rel_pos: np.ndarray,
        rel_vel: np.ndarray,
        ego_heading: float,
        ego_speed: float,
    ) -> EncounterInfo:
        """Classify encounter type based on COLREG rules.

        Args:
            rel_pos: Relative position of target [dx, dy]
            rel_vel: Relative velocity of target [dvx, dvy]
            ego_heading: Ego heading in radians
            ego_speed: Ego speed in m/s

        Returns:
            EncounterInfo with classification
        """
        distance = np.linalg.norm(rel_pos)

        # Relative bearing (angle to target from ego heading)
        bearing_to_target = np.arctan2(rel_pos[1], rel_pos[0])
        relative_bearing = self._normalize_angle(bearing_to_target - ego_heading)

        # Compute CPA and TCPA
        rel_speed_sq = np.dot(rel_vel, rel_vel)
        if rel_speed_sq > 1e-6:
            tcpa = -np.dot(rel_pos, rel_vel) / rel_speed_sq
            pos_at_cpa = rel_pos + rel_vel * max(0, tcpa)
            cpa = float(np.linalg.norm(pos_at_cpa))
        else:
            tcpa = float("inf")
            cpa = distance

        # Determine encounter type
        abs_bearing = abs(relative_bearing)

        # Target's course relative to us (from relative velocity)
        target_approach_angle = np.arctan2(-rel_vel[1], -rel_vel[0])
        approach_from_ahead = abs(self._normalize_angle(target_approach_angle - ego_heading)) < np.radians(45)

        if abs_bearing < self.HEAD_ON_ANGLE and approach_from_ahead:
            # Head-on: target nearly ahead and approaching
            encounter_type = EncounterType.HEAD_ON
        elif abs_bearing > self.OVERTAKING_ANGLE:
            # Target is behind us
            if tcpa > 0 and cpa < self.warning_cpa:
                encounter_type = EncounterType.BEING_OVERTAKEN
            else:
                encounter_type = EncounterType.NONE
        elif abs_bearing < self.OVERTAKING_ANGLE and not approach_from_ahead:
            # We are overtaking the target
            encounter_type = EncounterType.OVERTAKING
        elif relative_bearing > 0:
            # Target on our starboard - we are stand-on
            encounter_type = EncounterType.CROSSING_STAND_ON
        else:
            # Target on our port - we are give-way
            encounter_type = EncounterType.CROSSING_GIVE_WAY

        is_dangerous = cpa < self.danger_cpa and tcpa > 0 and tcpa < 60

        return EncounterInfo(
            target_id=0,
            encounter_type=encounter_type,
            relative_bearing=relative_bearing,
            distance=distance,
            cpa=cpa,
            tcpa=tcpa,
            relative_velocity=rel_vel,
            is_dangerous=is_dangerous,
        )

    def _get_avoidance_action(self, encounter: EncounterInfo, ego_heading: float) -> float:
        """Get avoidance heading rate based on encounter type.

        COLREG rules:
        - Head-on: Both vessels turn to starboard (right)
        - Crossing give-way: Turn to starboard to pass behind
        - Crossing stand-on: Maintain course (but can act if danger imminent)
        - Overtaking: Give-way vessel (overtaking) shall keep clear
        - Being overtaken: Stand-on, maintain course

        Args:
            encounter: Encounter information
            ego_heading: Current ego heading

        Returns:
            Heading rate for avoidance (positive = turn right/starboard)
        """
        enc_type = encounter.encounter_type

        if enc_type == EncounterType.HEAD_ON:
            # Rule 14: Both alter course to starboard
            return self.AVOIDANCE_TURN_RATE

        elif enc_type == EncounterType.CROSSING_GIVE_WAY:
            # Rule 15 & 16: Give-way vessel turns to starboard to pass behind
            return self.AVOIDANCE_TURN_RATE

        elif enc_type == EncounterType.CROSSING_STAND_ON:
            # Rule 17: Stand-on maintains course
            # But if danger is imminent, can take action
            if encounter.cpa < self.danger_cpa * 0.5:
                # Emergency avoidance - turn to port (away from starboard target)
                return -self.AVOIDANCE_TURN_RATE * 0.5
            return 0.0

        elif enc_type == EncounterType.OVERTAKING:
            # Rule 13: Overtaking vessel keeps clear
            # Turn to pass on the side with more room
            if encounter.relative_bearing > 0:
                # Target on starboard, pass on port
                return -self.AVOIDANCE_TURN_RATE
            else:
                # Target on port, pass on starboard
                return self.AVOIDANCE_TURN_RATE

        elif enc_type == EncounterType.BEING_OVERTAKEN:
            # Stand-on vessel, maintain course
            return 0.0

        return 0.0

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def get_config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "danger_cpa": self.danger_cpa,
            "warning_cpa": self.warning_cpa,
            "goal_weight": self.goal_weight,
        }


class SimpleAvoidancePolicy(BasePolicy):
    """Simplified avoidance policy without full COLREG implementation.

    This policy uses a simpler heuristic:
    - If target is close and ahead, turn away
    - If near boundary, turn toward center
    - Otherwise, head toward goal
    """

    def __init__(self, safety_distance: float = 80.0):
        """Initialize simple avoidance policy.

        Args:
            safety_distance: Minimum safe distance to targets (meters)
        """
        self.safety_distance = safety_distance

    @property
    def name(self) -> str:
        return "simple_avoidance"

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        """Predict action using simple heuristics."""
        ego_heading = observation[2]
        goal_rel = observation[4:6]
        boundary_left = observation[6]
        boundary_right = observation[7]
        target_rel_pos = observation[8:10]

        heading_rate = 0.0
        acceleration = 0.1  # Default: slight acceleration

        # Target avoidance
        target_dist = np.linalg.norm(target_rel_pos)
        if target_dist > 0.1 and target_dist < self.safety_distance:
            # Turn away from target
            target_bearing = np.arctan2(target_rel_pos[1], target_rel_pos[0])
            rel_bearing = target_bearing - ego_heading
            # Turn opposite to target bearing
            if rel_bearing > 0:
                heading_rate = -0.08  # Turn left
            else:
                heading_rate = 0.08  # Turn right
            acceleration = -0.3  # Slow down

        # Boundary avoidance
        elif boundary_left < 40:
            heading_rate = 0.05  # Turn right
        elif boundary_right < 40:
            heading_rate = -0.05  # Turn left

        # Goal seeking
        else:
            goal_heading = np.arctan2(goal_rel[1], goal_rel[0])
            heading_error = goal_heading - ego_heading
            while heading_error > np.pi:
                heading_error -= 2 * np.pi
            while heading_error < -np.pi:
                heading_error += 2 * np.pi
            heading_rate = np.clip(heading_error * 0.3, -0.05, 0.05)
            acceleration = 0.3

        return np.array(
            [np.clip(heading_rate, -0.1, 0.1), np.clip(acceleration, -1.0, 1.0)],
            dtype=np.float32,
        ), None

    def get_config(self) -> dict[str, Any]:
        return {"name": self.name, "safety_distance": self.safety_distance}
