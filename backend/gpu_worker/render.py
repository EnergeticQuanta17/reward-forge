"""Replay recorded qpos on the CPU with ``mujoco.Renderer`` (EGL) -> mp4 (plan section 3.4)."""
from __future__ import annotations

import os
from typing import Optional


def render_qpos_mp4(mj_model, qpos, path: str, dt: float, width: int = 480, height: int = 360,
                    max_fps: int = 30, max_frames: int = 1000, planar: Optional[bool] = None) -> dict:
    """``qpos`` is [T, nq] (already trimmed to the episode length). Returns {"frames", "fps", "path"}."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio.v2 as imageio
    import mujoco
    import numpy as np

    m = mj_model
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    data = mujoco.MjData(m)
    if planar is None:
        planar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "rootx") >= 0
    native_fps = 1.0 / dt
    fps = int(min(max_fps, round(native_fps)))
    stride = max(1, int(round(native_fps / fps)))
    idx = list(range(0, len(qpos), stride))[:max_frames]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = 1
    cam.distance = float(np.clip(2.2 * m.stat.extent, 2.5, 6.0))
    cam.azimuth, cam.elevation = (90.0, -10.0) if planar else (135.0, -20.0)
    frames = []
    with mujoco.Renderer(m, height=height, width=width) as renderer:
        for i in idx:
            data.qpos[:] = qpos[i]
            mujoco.mj_forward(m, data)
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps, macro_block_size=1)
    return {"frames": len(frames), "fps": fps, "path": path}
