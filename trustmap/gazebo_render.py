"""Two still pictures of the Gazebo setup for the report (Point 11a; illustration only).

    python -m trustmap.gazebo_render

Needs Linux with Gazebo Fortress (the `ign` command); run it from the repository
root. It builds test house 200,002 with the same exporter as the Gazebo
evaluation (trustmap.gazebo_export), places the robot at the living-room
viewpoint and the target where demo episode 200,002/1 had it, adds two extra
static cameras that exist only here, runs Gazebo headless for a few seconds and
keeps one image from each:

  results/figures/gazebo_scene.png  the whole house seen from above a corner
  results/figures/gazebo_robot.png  a close view of the robot

It also writes results/figures/gazebo_robot_points.json: where the robot's lidar,
camera and left wheel appear in the close view, so the figure script can label
them (the lidar and camera are sensors without a visible body in the model).

Fortress cameras only render while something subscribes to their topic, so the
script subscribes to each camera with `ign topic -e` and lets the camera's
<save> element write the PNG files.
"""

import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from trustmap.gazebo_export import (BASE_HEIGHT, WHEEL_RADIUS, WHEEL_SEPARATION, overhead_sdf, robot_sdf, target_sdf,
                                    world_sdf)
from trustmap.generator import ROBOT_RADIUS_M, generate_house

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "results" / "figures"
HOUSE = 200_002
DEMO = REPO / "results" / "demo" / "200002_1" / "episode.json"
LIVING = 1  # room index of the living room in house 200,002

Z_BASE = WHEEL_RADIUS + 0.02  # height of the robot's base link (gazebo_export.robot_sdf)
# Points of the robot in its own frame (x forward, y left, z up), from robot_sdf.
ROBOT_POINTS = {
    "lidar": (0.0, 0.0, Z_BASE + BASE_HEIGHT + 0.05),
    "camera": (ROBOT_RADIUS_M - 0.02, 0.0, Z_BASE + BASE_HEIGHT + 0.10),
    "wheel": (0.0, WHEEL_SEPARATION / 2, WHEEL_RADIUS),
}

# The two picture cameras: position, point looked at, horizontal field of view, image size.
ROBOT_YAW = 0.0
ROBOT_VIEW = dict(offset=(0.55, 0.80, 0.36), look_z=0.15, fov=0.75, size=(1200, 900))
SCENE_VIEW = dict(xyz=(13.5, -4.5, 10.0), look=(5.0, 6.0, 0.0), fov=0.85, size=(1600, 1200))


def look_at(eye, target):
    """Pitch and yaw that point a camera (looking along its x axis) from eye to target."""
    dx, dy, dz = (t - e for t, e in zip(target, eye))
    return math.atan2(-dz, math.hypot(dx, dy)), math.atan2(dy, dx)


def camera_sdf(name, eye, target, fov, size, save_dir):
    pitch, yaw = look_at(eye, target)
    w, h = size
    return f"""
  <model name='{name}'><static>true</static><pose>{eye[0]:.3f} {eye[1]:.3f} {eye[2]:.3f} 0 {pitch:.4f} {yaw:.4f}</pose>
    <link name='l'><sensor name='{name}' type='camera'><topic>{name}/image</topic>
      <update_rate>5</update_rate><always_on>1</always_on>
      <camera><horizontal_fov>{fov}</horizontal_fov><image><width>{w}</width><height>{h}</height></image>
        <clip><near>0.05</near><far>60</far></clip><save enabled='true'><path>{save_dir}</path></save></camera>
    </sensor></link></model>"""


def project(eye, target, fov, size, point):
    """Pixel (u, v) of a world point in a pinhole camera that looks from eye to target."""
    pitch, yaw = look_at(eye, target)
    d = [p - e for p, e in zip(point, eye)]
    # World -> camera frame: undo yaw (about z), then pitch (about y).
    x1 = math.cos(yaw) * d[0] + math.sin(yaw) * d[1]
    y1 = -math.sin(yaw) * d[0] + math.cos(yaw) * d[1]
    z1 = d[2]
    xc = math.cos(pitch) * x1 - math.sin(pitch) * z1
    zc = math.sin(pitch) * x1 + math.cos(pitch) * z1
    w, h = size
    f = (w / 2) / math.tan(fov / 2)
    return w / 2 - f * y1 / xc, h / 2 - f * zc / xc


def main():
    layout = generate_house(HOUSE)
    demo = json.loads(DEMO.read_text())
    rx, ry = layout.viewpoint_xy(LIVING)
    sx, sy = layout.viewpoint_xy(0)

    world = world_sdf(layout)
    world = world.replace(robot_sdf(sx, sy), robot_sdf(rx, ry, ROBOT_YAW))
    world = world.replace(overhead_sdf(layout), "")
    tx, ty = demo["object_xy_m"]

    c, s = math.cos(ROBOT_YAW), math.sin(ROBOT_YAW)
    ox, oy, oz = ROBOT_VIEW["offset"]
    robot_eye = (rx + c * ox - s * oy, ry + s * ox + c * oy, oz)
    robot_look = (rx, ry, ROBOT_VIEW["look_z"])

    tmp = Path(tempfile.mkdtemp(prefix="gazebo_render_"))
    (tmp / "robot").mkdir()
    (tmp / "scene").mkdir()
    extra = (camera_sdf("robot_view", robot_eye, robot_look, ROBOT_VIEW["fov"], ROBOT_VIEW["size"], tmp / "robot")
             + camera_sdf("scene_view", SCENE_VIEW["xyz"], SCENE_VIEW["look"], SCENE_VIEW["fov"], SCENE_VIEW["size"],
                          tmp / "scene")
             + "\n" + target_sdf("target", tx, ty).replace("<sdf version='1.8'>", "").replace("</sdf>", ""))
    world = world.replace("</world>", extra + "\n</world>")
    (tmp / "world.sdf").write_text(world)

    gz = subprocess.Popen(["ign", "gazebo", "-s", "-r", "--iterations", "100000", str(tmp / "world.sdf")],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            topics = subprocess.run(["ign", "topic", "-l"], capture_output=True, text=True).stdout
            if "/scene_view/image" in topics and "/robot_view/image" in topics:
                break
            time.sleep(1)
        else:
            raise RuntimeError("Gazebo did not start the picture cameras within 60 s")
        for topic in ("/robot_view/image", "/scene_view/image"):
            subprocess.run(["ign", "topic", "-e", "-t", topic, "-n", "3"], stdout=subprocess.DEVNULL, timeout=60)
    finally:
        gz.terminate()
        gz.wait(timeout=30)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sub, name in (("robot", "gazebo_robot.png"), ("scene", "gazebo_scene.png")):
        files = sorted((tmp / sub).glob("*.png"), key=lambda p: p.stat().st_mtime)
        if not files:
            raise RuntimeError(f"no image was saved for {sub}")
        shutil.copy(files[-1], OUT_DIR / name)
        print(f"saved {OUT_DIR / name}")

    points = {}
    for name, (px, py, pz) in ROBOT_POINTS.items():
        world_pt = (rx + c * px - s * py, ry + s * px + c * py, pz)
        points[name] = project(robot_eye, robot_look, ROBOT_VIEW["fov"], ROBOT_VIEW["size"], world_pt)
    (OUT_DIR / "gazebo_robot_points.json").write_text(json.dumps(points, indent=1))
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
