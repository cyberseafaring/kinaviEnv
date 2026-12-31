"""North-up research raster and synchronized instruction/action transition."""

import numpy as np
import shapely as sh
from PIL import Image, ImageDraw


def chart_frame(env, size=384, radius=1500.):
    """Local metric crop. Gray is unknown, not water. No future AIS positions."""
    world = env.unwrapped
    chart = world._chart
    if chart is None:
        raise ValueError("Reset with replay_mode='asof' before capturing a chart")
    ego = world._ego_state
    x, y = ego.position.x, ego.position.y
    scale = size / (2 * radius)
    grid = (np.arange(size) + .5 - size / 2) / scale
    east, north = x + grid[None, :], y - grid[:, None]
    rgb = np.full((size, size, 3), 198, dtype=np.uint8)
    inside = sh.contains_xy(chart.extent, east, north)
    rgb[inside] = [211, 238, 250]
    rgb[inside & sh.contains_xy(chart.fairwy, east, north)] = [137, 202, 219]
    rgb[inside & sh.contains_xy(chart.lndare, east, north)] = [217, 195, 149]
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)

    def pixel(pos):
        return (size / 2 + (pos.x - x) * scale, size / 2 - (pos.y - y) * scale)

    draw.line([pixel(w.position) for w in world._route.waypoints], "#28604f", 2)
    for vessel in [t.state for t in world._all_render_targets] + [ego]:
        u, v = pixel(vessel.position)
        color = "#00295c" if vessel is ego else "#b33719"
        draw.ellipse((u-3, v-3, u+3, v+3), fill=color)
        draw.line((u, v, u+30*scale*vessel.velocity.vx, v-30*scale*vessel.velocity.vy),
                  color, 2)
    return np.asarray(image)


def capture_step(env, instruction, action):
    """Record a supplied command and applied action, without claiming expert labels."""
    if not instruction.strip() or not env.action_space.contains(action):
        raise ValueError("Expected a nonempty instruction and an in-range action")
    world = env.unwrapped
    image = chart_frame(env)
    now = world._episode_start_ms + int(world._current_time * 1000)
    obs, reward, terminated, truncated, info = env.step(action)
    return dict(image=image, instruction=instruction, action=np.asarray(action).copy(),
                time_ms=now, next_time_ms=info["ais_time_ms"], area_id=info["area_id"],
                next_obs=obs, reward=reward, terminated=terminated, truncated=truncated)
