"""Metric chart context for the bundled Yangtze data. For simulation only."""

import json
from pathlib import Path

import numpy as np
import shapely as sh
from shapely.ops import transform


class ChartContext:
    def __init__(self, area_id, projector):
        path = Path(__file__).resolve().parents[1] / "data" / "enc_cache" / f"{area_id}.geojson"
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["area_id"] != area_id:
            raise ValueError("ENC area mismatch")

        def project(x, y, z=None):
            return projector.to_local(np.asarray(x), np.asarray(y))

        self.extent = transform(project, sh.box(*doc["metadata"]["bbox_wgs84"]))
        for name in ("lndare", "fairwy"):
            parts = [transform(project, sh.geometry.shape(f["geometry"])).buffer(0)
                     for f in doc["features"] if f["properties"]["layer"] == name]
            if not parts:
                raise ValueError(f"No {name} coverage for {area_id}")
            layer = sh.union_all(parts)
            sh.prepare(layer)
            setattr(self, name, layer)
        sh.prepare(self.extent)

    def admissible(self, paths):
        """Entire sampled polyline inside cache extent and clear of land."""
        lines = sh.linestrings(paths)
        return sh.covers(self.extent, lines) & ~sh.intersects(self.lndare, lines)

    def describe(self, xy):
        point = sh.Point(xy)
        return dict(in_extent=bool(self.extent.covers(point)),
                    on_land=bool(self.lndare.intersects(point)),
                    in_fairway=bool(self.fairwy.covers(point)),
                    land_distance_m=float(point.distance(self.lndare)))
