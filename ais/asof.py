"""Past-only replay of recent reports. SOG in the packaged AIS is in knots."""

from bisect import bisect_right
from math import cos, isfinite, radians, sin

from ..core import Position, ShipDimensions, ShipState, TargetShip, Velocity
from .coverage import KNOT


def asof_target(records, now_ms, projector, max_age_ms=30000):
    index = bisect_right(records, now_ms, key=lambda r: r.timestamp_ms) - 1
    if index < 0:
        return None
    rec = records[index]
    age = now_ms - rec.timestamp_ms
    if (age > max_age_ms or rec.sog is None or rec.cog is None
            or not 0 <= rec.sog < 102.2 or not 0 <= rec.cog < 360
            or not isfinite(rec.longitude) or not isfinite(rec.latitude)):
        return None
    angle = radians(rec.cog)
    vx, vy = rec.sog * KNOT * sin(angle), rec.sog * KNOT * cos(angle)
    x, y = projector.to_local(rec.longitude, rec.latitude)
    return TargetShip(
        mmsi=rec.mmsi,
        state=ShipState(position=Position(x + vx * age / 1000, y + vy * age / 1000),
                        velocity=Velocity(vx, vy), heading=rec.cog, rot=0.,
                        dimensions=ShipDimensions(length=rec.ship_length or 50.,
                                                  width=rec.ship_width or 10.)),
        ship_type=rec.ship_type or 0,
    )
