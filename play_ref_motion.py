"""Render reference motion data as video with tennis ball and bounce detection."""
import os
import sys
import types
os.environ["MUJOCO_GL"] = "glfw"  # macOS compatible

# Stub out latent_mj.envs to prevent the heavy import chain
sys.modules["latent_mj.envs"] = types.ModuleType("latent_mj.envs")

import numpy as np
import mujoco
import imageio.v2 as imageio
from tqdm import tqdm

from latent_mj.utils.dataset.traj_class import Trajectory

# Paths
ASSET_DIR = os.path.join(os.path.dirname(__file__), "storage", "assets", "unitree_g1")
XML_PATH = os.path.join(ASSET_DIR, "scene_tennis_court.xml")
MOCAP_DIR = os.path.join(os.path.dirname(__file__), "storage", "data", "mocap", "Tennis", "p1")

CLIPS = [
    "Random_001_Tennis 001",
    "Random_002_Tennis 001",
    "Random_003_Tennis 001",
    "Random_004_Tennis 001",
]

# Court boundaries for in/out classification (singles)
COURT_X_MIN, COURT_X_MAX = 0.0, 23.77
COURT_Y_MIN, COURT_Y_MAX = -4.115, 4.115
NET_X = 11.885
SERVICE_LINE_NEAR = 5.485
SERVICE_LINE_FAR = 18.285


def classify_landing(x, y):
    """Classify where the ball landed relative to the court."""
    in_x = COURT_X_MIN <= x <= COURT_X_MAX
    in_y = COURT_Y_MIN <= y <= COURT_Y_MAX
    if not (in_x and in_y):
        return "OUT"
    if x < NET_X:
        # Near side
        if x < SERVICE_LINE_NEAR:
            zone = "near baseline"
        else:
            zone = "near service box"
        side = "left" if y < 0 else "right"
    else:
        # Far side
        if x > SERVICE_LINE_FAR:
            zone = "far baseline"
        else:
            zone = "far service box"
        side = "left" if y < 0 else "right"
    return f"IN ({zone}, {side})"


def find_ball_court_contacts(model, data, ball_geom_id, court_geom_ids):
    """Check if the ball is in contact with any court surface."""
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = c.geom1, c.geom2
        if (g1 == ball_geom_id and g2 in court_geom_ids) or \
           (g2 == ball_geom_id and g1 in court_geom_ids):
            return c.pos.copy()  # contact position in world frame
    return None


def render_ref_motion(clip_name: str, output_path: str):
    # Load MuJoCo model
    spec = mujoco.MjSpec.from_file(XML_PATH)
    model = spec.compile()
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002

    # Load trajectory
    traj_path = os.path.join(MOCAP_DIR, f"{clip_name}.npz")
    traj = Trajectory.load(traj_path, backend=np)
    qpos_traj = np.array(traj.data.qpos)
    qvel_traj = np.array(traj.data.qvel)
    n_frames = qpos_traj.shape[0]

    # Find geom IDs for ball and court surfaces
    ball_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    court_geom_ids = set()
    for name in ["floor", "court_surface"]:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            court_geom_ids.add(gid)

    # Find ball body and its qpos/qvel address
    ball_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tennis_ball")
    ball_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_joint")
    ball_qpos_adr = model.jnt_qposadr[ball_jnt_id]
    ball_qvel_adr = model.jnt_dofadr[ball_jnt_id]

    # Number of robot DOFs (everything before the ball's free joint)
    robot_nq = ball_qpos_adr
    robot_nv = ball_qvel_adr

    print(f"Clip: {clip_name}")
    print(f"Frames: {n_frames}, Duration: {n_frames / traj.info.frequency:.1f}s at {traj.info.frequency} Hz")

    # Setup renderer
    renderer = mujoco.Renderer(model, height=720, width=1280)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = imageio.get_writer(output_path, fps=int(traj.info.frequency))
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "broadcast")

    # Ball initial state: serve from far side toward robot
    # Start high on far side, with velocity toward near side
    ball_start_pos = [20.0, 0.5, 2.5]    # far court, slightly off-center, 2.5m high
    ball_start_vel = [-12.0, -0.5, -1.0]  # ~12 m/s toward near side, slight arc down

    # Physics substeps per render frame (trajectory is at 50Hz, physics at 500Hz)
    n_substeps = int((1.0 / traj.info.frequency) / model.opt.timestep)

    # Bounce tracking
    bounces = []
    was_in_contact = False

    # Initialize ball state
    data.qpos[ball_qpos_adr:ball_qpos_adr + 3] = ball_start_pos
    data.qpos[ball_qpos_adr + 3:ball_qpos_adr + 7] = [1, 0, 0, 0]  # quaternion
    data.qvel[ball_qvel_adr:ball_qvel_adr + 3] = ball_start_vel
    data.qvel[ball_qvel_adr + 3:ball_qvel_adr + 6] = [0, 0, 0]

    for i in tqdm(range(n_frames), desc=clip_name):
        # Set robot pose from reference (kinematic puppet)
        data.qpos[:robot_nq] = qpos_traj[i]
        data.qvel[:robot_nv] = qvel_traj[i]

        # Step physics for the ball (multiple substeps per render frame)
        for _ in range(n_substeps):
            mujoco.mj_step(model, data)
            # Re-pin robot pose each substep so it doesn't drift
            data.qpos[:robot_nq] = qpos_traj[i]
            data.qvel[:robot_nv] = qvel_traj[i]

        # Detect ball-court contact
        contact_pos = find_ball_court_contacts(model, data, ball_geom_id, court_geom_ids)
        if contact_pos is not None and not was_in_contact:
            # New bounce detected
            bx, by, bz = contact_pos
            classification = classify_landing(bx, by)
            bounces.append({
                "frame": i,
                "time": i / traj.info.frequency,
                "pos": (bx, by, bz),
                "classification": classification,
            })
            print(f"  Bounce #{len(bounces)} at t={i/traj.info.frequency:.2f}s: "
                  f"x={bx:.2f}, y={by:.2f} -> {classification}")
            was_in_contact = True
        elif contact_pos is None:
            was_in_contact = False

        # Render
        renderer.update_scene(data, camera=cam_id)
        pixels = renderer.render()
        writer.append_data(pixels)

    writer.close()
    renderer.close()

    print(f"  Total bounces: {len(bounces)}")
    print(f"Saved: {output_path}\n")
    return bounces


if __name__ == "__main__":
    all_bounces = {}
    for clip in CLIPS:
        bounces = render_ref_motion(clip, f"storage/videos/ref_motion/{clip}.mp4")
        all_bounces[clip] = bounces
