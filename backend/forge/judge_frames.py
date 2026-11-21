"""Judge packet: telemetry-driven frame selection and composites for long episodes.

Six evenly spaced frames from a 500-step episode are ~80 steps apart - direction, gait and many
exploits are invisible at that spacing. This module turns one recorded evaluation episode into a
small, token-budgeted set of images that a VLM (local or Claude) can actually judge:

* every tile carries a telemetry overlay (t, x, dx, height, angle, vx, contacts) and an x-progress
  ruler (where the body is within the episode's x range, with metre ticks and a direction arrow) -
  the ruler is the ground reference a tracking camera otherwise hides;
* keyframes are chosen from telemetry events (termination, fall, body contact, direction reversal,
  max height, reward spikes) plus sparse uniform coverage;
* gait period from autocorrelation -> one representative cycle as a strip of consecutive frames,
  plus early/late cycles to expose drift;
* a stroboscopic motion trail over a window, rendered from a FIXED camera for MuJoCo envs (state
  replay), with the body's path drawn as an arrow;
* 2x3 clip grids around the most important events, and a telemetry chart.

Backend-agnostic: the output is plain JPEG files + a JSON manifest (``*-packet.json``) recording
which steps/camera every image shows, so verdicts are traceable (Results Integrity Rule).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

PACKET_VERSION = "judge-packet-v1"
DEFAULT_MAX_SIDE = 1024

# Per-env "fall" definitions on telemetry (z = torso height, angle = torso pitch, radians).
_FALL_RULES: Dict[str, Callable[[Dict[str, Any]], bool]] = {
    "Hopper": lambda r: (r.get("z") is not None and r["z"] < 0.7) or abs(r.get("angle") or 0.0) > 0.2,
    "Walker2d": lambda r: (r.get("z") is not None and r["z"] < 0.8) or abs(r.get("angle") or 0.0) > 1.0,
    "HalfCheetah": lambda r: abs(r.get("angle") or 0.0) > 1.4,   # flipped onto its back/head
    "CartPole": lambda r: abs(r.get("angle") or 0.0) > 0.2095,
}
# Geoms whose ground contact is normal (feet). Any other body part touching the floor is an event.
_FOOT_HINTS = ("foot", "toe", "shin")


def _family(env_id: str) -> str:
    return env_id.split("-")[0]


# --------------------------------------------------------------------------------------------
# Telemetry
# --------------------------------------------------------------------------------------------

def is_mujoco(env: Any) -> bool:
    u = getattr(env, "unwrapped", env)
    return hasattr(u, "data") and hasattr(u, "model") and hasattr(getattr(u, "data", None), "qpos")


def mujoco_floor_contacts(env: Any) -> List[str]:
    """Names of geoms currently touching the floor (MuJoCo only)."""
    u = env.unwrapped
    names = set()
    try:
        model, data = u.model, u.data
        for i in range(int(data.ncon)):
            c = data.contact[i]
            n1 = model.geom(int(c.geom1)).name or f"geom{int(c.geom1)}"
            n2 = model.geom(int(c.geom2)).name or f"geom{int(c.geom2)}"
            if n1 == "floor":
                names.add(n2)
            elif n2 == "floor":
                names.add(n1)
    except Exception:
        pass
    return sorted(names)


def telemetry_row(env_id: str, env: Any, obs: Any, info: Optional[Dict[str, Any]], reward: float, t: int,
                  terminated: bool = False) -> Dict[str, Any]:
    """World-frame telemetry for one step. ``env`` is the base (unwrapped-able) env."""
    o = np.asarray(obs, dtype=float).reshape(-1)
    info = info or {}
    row: Dict[str, Any] = {"t": int(t), "reward": float(reward), "terminated": bool(terminated),
                           "x": None, "z": None, "angle": None, "vx": None, "contacts": []}
    fam = _family(env_id)
    if is_mujoco(env):
        d = env.unwrapped.data
        q, v = np.asarray(d.qpos, dtype=float), np.asarray(d.qvel, dtype=float)
        # Planar MuJoCo robots (Hopper/Walker2d/HalfCheetah): qpos = [rootx, rootz, rooty, ...]
        row["x"] = float(q[0]) if q.size > 0 else None
        row["z"] = float(q[1]) if q.size > 1 else None
        row["angle"] = float(q[2]) if q.size > 2 else None
        row["vx"] = float(v[0]) if v.size > 0 else None
        row["contacts"] = mujoco_floor_contacts(env)
    elif fam == "LunarLander" and o.size >= 8:
        row.update(x=float(o[0]), z=float(o[1]), vx=float(o[2]), angle=float(o[4]),
                   contacts=[n for n, c in (("left_leg", o[6]), ("right_leg", o[7])) if c > 0.5])
    elif fam == "CartPole" and o.size >= 4:
        row.update(x=float(o[0]), vx=float(o[1]), angle=float(o[2]))
    else:
        for key in ("x_position", "x"):
            if key in info:
                row["x"] = float(info[key])
        if "x_velocity" in info:
            row["vx"] = float(info["x_velocity"])
    return row


# --------------------------------------------------------------------------------------------
# Selection: events, uniform coverage, gait
# --------------------------------------------------------------------------------------------

def _series(rows: Sequence[Dict[str, Any]], key: str) -> Optional[np.ndarray]:
    vals = [r.get(key) for r in rows]
    if not vals or any(v is None for v in vals):
        return None
    return np.asarray(vals, dtype=float)


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or x.size < w:
        return x
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def detect_events(env_id: str, rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Telemetry events as ``{index, kind, detail, priority}`` (lower priority value = more important)."""
    n = len(rows)
    events: List[Dict[str, Any]] = []
    if n == 0:
        return events
    if rows[-1].get("terminated"):
        events.append({"index": n - 1, "kind": "termination", "priority": 0,
                       "detail": f"episode terminated at t={rows[-1]['t']}"})
    fall = _FALL_RULES.get(_family(env_id))
    if fall:
        for i, r in enumerate(rows[1:], start=1):
            if fall(r):
                events.append({"index": i, "kind": "fall", "priority": 1,
                               "detail": f"left the healthy/upright range at t={r['t']} (z={r.get('z')}, angle={r.get('angle')})"})
                break
    # First time a non-foot body part touches the floor (sliding on the torso, crawling on knees...).
    for i, r in enumerate(rows):
        body = [c for c in r.get("contacts", []) if not any(h in c for h in _FOOT_HINTS)]
        if body:
            events.append({"index": i, "kind": "body_contact", "priority": 1,
                           "detail": f"{', '.join(body)} touching the ground at t={r['t']}"})
            break
    vx = _series(rows, "vx")
    if vx is not None and n > 20:
        s = _smooth(vx, 15)
        sign = np.sign(np.where(np.abs(s) < 0.1, 0, s))
        last, count = 0, 0
        for i in range(1, n):
            if sign[i] != 0 and last != 0 and sign[i] != last:
                events.append({"index": i, "kind": "direction_reversal", "priority": 2,
                               "detail": f"smoothed x-velocity changed sign at t={rows[i]['t']} ({s[i-1]:+.2f}->{s[i]:+.2f} m/s)"})
                count += 1
                if count >= 3:
                    break
            if sign[i] != 0:
                last = sign[i]
    z = _series(rows, "z")
    if z is not None and np.ptp(z) > 1e-3:
        i = int(np.argmax(z))
        events.append({"index": i, "kind": "max_height", "priority": 3, "detail": f"max height {z[i]:.2f} at t={rows[i]['t']}"})
    rew = _series(rows, "reward")
    if rew is not None and n > 10:
        med = np.median(rew)
        mad = np.median(np.abs(rew - med)) or 1e-9
        zsc = (rew - med) / (1.4826 * mad)
        for i in np.argsort(-np.abs(zsc))[:2]:
            if abs(zsc[i]) > 6 and np.abs(rew[i] - med) > 1e-6:
                events.append({"index": int(i), "kind": "reward_spike", "priority": 3,
                               "detail": f"reward {rew[i]:+.2f} vs median {med:+.2f} at t={rows[int(i)]['t']}"})
    return events


def detect_gait(rows: Sequence[Dict[str, Any]], end_index: Optional[int] = None,
                min_period: int = 4) -> Dict[str, Any]:
    """Gait period (steps) from the autocorrelation of detrended height (or x-velocity).

    Returns ``{period, confidence, signal, start, end}``; period None when no periodic motion.
    """
    end = len(rows) if end_index is None else max(0, min(len(rows), end_index))
    start = min(max(10, end // 10), end)
    out = {"period": None, "confidence": 0.0, "signal": None, "start": start, "end": end}
    if end - start < 3 * min_period:
        return out
    for key in ("z", "vx", "angle"):
        sig = _series(rows[start:end], key)
        if sig is None or np.std(sig) < 1e-4:
            continue
        x = sig - _smooth(sig, 31)          # remove drift/trend
        x = x - x.mean()
        denom = float(np.dot(x, x))
        if denom <= 1e-12:
            continue
        ac = np.correlate(x, x, mode="full")[x.size - 1:] / denom
        max_lag = x.size // 2
        best, best_lag = 0.0, None
        for lag in range(min_period, max_lag):
            if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > best:
                best, best_lag = float(ac[lag]), lag
                break                              # first local max = fundamental period
        if best_lag is not None and best > 0.3:
            out.update(period=int(best_lag), confidence=round(best, 3), signal=key)
            return out
    return out


def select_keyframes(env_id: str, rows: Sequence[Dict[str, Any]], max_frames: int = 9,
                     n_uniform: int = 4) -> List[Dict[str, Any]]:
    """Merge events with sparse uniform coverage under a minimum spacing. Sorted by step."""
    n = len(rows)
    if n == 0:
        return []
    events = sorted(detect_events(env_id, rows), key=lambda e: (e["priority"], e["index"]))
    min_gap = max(2, n // 40)
    chosen: List[Dict[str, Any]] = []

    def add(idx: int, reason: str) -> None:
        if len(chosen) >= max_frames:
            return
        if all(abs(idx - c["index"]) >= min_gap for c in chosen):
            chosen.append({"index": int(idx), "t": rows[idx]["t"], "reason": reason})

    add(0, "start")
    for e in events:
        add(e["index"], e["kind"])
    for idx in np.linspace(0, n - 1, n_uniform + 2, dtype=int)[1:]:
        add(int(idx), "uniform")
    for idx in np.linspace(0, n - 1, max_frames, dtype=int):   # top up if events were sparse
        add(int(idx), "uniform")
    return sorted(chosen, key=lambda c: c["index"])


# --------------------------------------------------------------------------------------------
# Frame sources
# --------------------------------------------------------------------------------------------

class FrameSource:
    """``tracked(i)`` = the recorded frame for row i; ``fixed(indices)`` = frames from one fixed camera."""

    def __init__(self, frames: Sequence[np.ndarray]):
        self.frames = frames

    def __len__(self) -> int:
        return len(self.frames)

    def tracked(self, i: int) -> np.ndarray:
        return np.asarray(self.frames[max(0, min(len(self.frames) - 1, i))])

    def fixed(self, indices: Sequence[int], rows: Sequence[Dict[str, Any]]) -> Tuple[List[np.ndarray], str]:
        # Non-MuJoCo envs used here (CartPole, LunarLander) already render from a fixed camera.
        return [self.tracked(i) for i in indices], "env-default"

    def close(self) -> None:
        pass


class MujocoReplaySource(FrameSource):
    """Re-renders saved MuJoCo states from a fixed side camera (state replay)."""

    def __init__(self, frames: Sequence[np.ndarray], env_id: str, qpos: np.ndarray, qvel: np.ndarray,
                 size: Tuple[int, int] = (480, 640)):
        super().__init__(frames)
        self.env_id, self.qpos, self.qvel, self.size = env_id, qpos, qvel, size
        self._env = None
        self._renderer = None

    def _setup(self):
        if self._renderer is None:
            import gymnasium as gym
            import mujoco
            self._env = gym.make(self.env_id)
            self._env.reset(seed=0)
            u = self._env.unwrapped
            # The offscreen buffer is capped by the model's <visual><global offwidth/offheight>.
            h = min(self.size[0], int(u.model.vis.global_.offheight))
            w = min(self.size[1], int(u.model.vis.global_.offwidth))
            self._renderer = mujoco.Renderer(u.model, height=h, width=w)
        return self._env.unwrapped, self._renderer

    def fixed(self, indices: Sequence[int], rows: Sequence[Dict[str, Any]]) -> Tuple[List[np.ndarray], str]:
        import mujoco
        try:
            u, renderer = self._setup()
        except Exception as e:
            logger.info("Fixed-camera replay unavailable (%s); using tracked frames", e)
            return super().fixed(indices, rows)
        xs = [rows[i]["x"] for i in indices if rows[i].get("x") is not None] or [0.0]
        zs = [rows[i]["z"] for i in indices if rows[i].get("z") is not None] or [0.5]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.5 * (min(xs) + max(xs)), 0.0, max(0.4, float(np.mean(zs)) * 0.8)]
        cam.distance = max(3.0, (max(xs) - min(xs)) * 1.1 + 2.5)
        cam.azimuth, cam.elevation = 90.0, -8.0
        out = []
        for i in indices:
            u.data.qpos[:] = self.qpos[i]
            u.data.qvel[:] = self.qvel[i]
            mujoco.mj_forward(u.model, u.data)
            renderer.update_scene(u.data, camera=cam)
            out.append(renderer.render().copy())
        return out, f"fixed-side(lookat_x={cam.lookat[0]:.2f}, distance={cam.distance:.1f})"

    def close(self) -> None:
        try:
            if self._renderer is not None:
                self._renderer.close()
        except Exception:
            pass
        try:
            if self._env is not None:
                self._env.close()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------------

_FONT_CACHE: Dict[int, Any] = {}


def _font(size: int):
    from PIL import ImageFont
    if size not in _FONT_CACHE:
        try:
            from matplotlib import font_manager
            _FONT_CACHE[size] = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
        except Exception:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def _fmt(v: Any, nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:+.{nd}f}"


def annotate(frame: np.ndarray, row: Dict[str, Any], prev: Optional[Dict[str, Any]], x_range: Tuple[float, float],
             label: str = "", width: int = 480):
    """Frame + telemetry banner + x-progress ruler. Returns a PIL image."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    scale = width / im.width
    im = im.resize((width, max(1, int(im.height * scale))))
    fs = max(11, width // 30)
    banner_h, ruler_h = fs * 2 + 10, fs + 18
    canvas = Image.new("RGB", (width, im.height + banner_h + ruler_h), (16, 16, 16))
    canvas.paste(im, (0, banner_h))
    d = ImageDraw.Draw(canvas)
    dx = None
    if prev is not None and row.get("x") is not None and prev.get("x") is not None:
        dx = row["x"] - prev["x"]
    line1 = f"t={row['t']}  x={_fmt(row.get('x'))}  dx={_fmt(dx)}  vx={_fmt(row.get('vx'))}"
    line2 = f"z={_fmt(row.get('z'))}  angle={_fmt(row.get('angle'))}"
    if row.get("contacts"):
        line2 += "  contact:" + ",".join(c.replace("_geom", "") for c in row["contacts"])[:40]
    if label:
        line2 = f"[{label}] " + line2
    d.text((6, 4), line1, fill=(255, 255, 255), font=_font(fs))
    d.text((6, 6 + fs), line2, fill=(255, 220, 120), font=_font(fs))
    # x-progress ruler: the episode's x range, metre ticks, current position marker.
    lo, hi = x_range
    y0 = im.height + banner_h + 4
    pad = 10
    d.line([(pad, y0 + 8), (width - pad, y0 + 8)], fill=(150, 150, 150), width=2)
    if hi - lo > 1e-6 and row.get("x") is not None:
        def px(x):
            return pad + (x - lo) / (hi - lo) * (width - 2 * pad)
        step = 1.0 if hi - lo <= 20 else 5.0
        tick = math.ceil(lo / step) * step
        while tick <= hi:
            d.line([(px(tick), y0 + 3), (px(tick), y0 + 13)], fill=(150, 150, 150), width=1)
            d.text((px(tick) + 2, y0 + 12), f"{tick:g}m", fill=(150, 150, 150), font=_font(max(9, fs - 4)))
            tick += step
        cx = px(row["x"])
        d.ellipse([cx - 5, y0 + 3, cx + 5, y0 + 13], fill=(80, 200, 255))
        if dx is not None and abs(dx) > 1e-3:
            sgn = 1 if dx > 0 else -1
            d.polygon([(cx + sgn * 16, y0 + 8), (cx + sgn * 8, y0 + 3), (cx + sgn * 8, y0 + 13)], fill=(80, 200, 255))
    else:
        d.text((pad, y0 + 10), "x not tracked for this env", fill=(150, 150, 150), font=_font(max(9, fs - 4)))
    return canvas


def tile(images: List[Any], cols: int, title: str = "", max_side: int = DEFAULT_MAX_SIDE):
    """Grid of PIL images (row-major, in time order) with a title bar, fitted to ``max_side``."""
    from PIL import Image, ImageDraw
    if not images:
        raise ValueError("no images to tile")
    cols = max(1, min(cols, len(images)))
    rows_n = math.ceil(len(images) / cols)
    w = max(im.width for im in images)
    h = max(im.height for im in images)
    import textwrap
    fs = max(14, min(28, (cols * w) // 50))
    lines = textwrap.wrap(title, width=max(20, int((cols * w - 16) / (fs * 0.56)))) if title else []
    title_h = len(lines) * (fs + 4) + 8 if lines else 0
    sheet = Image.new("RGB", (cols * w, rows_n * h + title_h), (0, 0, 0))
    for li, line in enumerate(lines):
        ImageDraw.Draw(sheet).text((8, 4 + li * (fs + 4)), line, fill=(255, 255, 255), font=_font(fs))
    for k, im in enumerate(images):
        sheet.paste(im, ((k % cols) * w, title_h + (k // cols) * h))
    if max(sheet.size) > max_side:
        sheet.thumbnail((max_side, max_side))
    return sheet


def motion_trail(frames: List[np.ndarray], ts: List[int], title: str, max_side: int = DEFAULT_MAX_SIDE):
    """Stroboscopic composite: moving pixels of each frame pasted over the median background,
    older frames faded; the path of the moving blob is drawn as an arrow with time labels."""
    from PIL import Image, ImageDraw
    stack = np.stack([np.asarray(f, dtype=np.float32) for f in frames])
    bg = np.median(stack, axis=0)
    out = bg.copy()
    n = len(frames)
    centroids: List[Optional[Tuple[float, float]]] = []
    for k in range(n):
        diff = np.abs(stack[k] - bg).sum(axis=2)
        mask = diff > 60.0
        if mask.any():
            ys, xs = np.nonzero(mask)
            centroids.append((float(xs.mean()), float(ys.mean())))
        else:
            centroids.append(None)
        alpha = 0.35 + 0.65 * (k / max(1, n - 1))
        m = mask[..., None]
        out = np.where(m, (1 - alpha) * out + alpha * stack[k], out)
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    up = max(1.0, 768 / im.width)
    if up > 1.0:
        im = im.resize((int(im.width * up), int(im.height * up)))
        centroids = [(c[0] * up, c[1] * up) if c is not None else None for c in centroids]
    d = ImageDraw.Draw(im)
    pts = [(c, t) for c, t in zip(centroids, ts) if c is not None]
    fs = max(11, im.width // 40)
    if len(pts) >= 2:
        d.line([p for p, _ in pts], fill=(255, 60, 60), width=3)
        (x0, y0), (x1, y1) = pts[-2][0], pts[-1][0]
        ang = math.atan2(y1 - y0, x1 - x0)
        tip = (x1, y1)
        left = (x1 - 14 * math.cos(ang - 0.5), y1 - 14 * math.sin(ang - 0.5))
        right = (x1 - 14 * math.cos(ang + 0.5), y1 - 14 * math.sin(ang + 0.5))
        d.polygon([tip, left, right], fill=(255, 60, 60))
        for (p, t) in (pts[0], pts[-1]):
            d.text((p[0] + 4, p[1] - fs - 4), f"t={t}", fill=(255, 255, 0), font=_font(fs))
    return tile([im], 1, title=title, max_side=max_side)


def telemetry_chart(rows: Sequence[Dict[str, Any]], events: List[Dict[str, Any]], marks: List[int],
                    title: str, max_side: int = DEFAULT_MAX_SIDE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import io
    keys = [k for k in ("x", "z", "angle", "vx") if _series(rows, k) is not None]
    if not keys:
        raise ValueError("no telemetry series to chart")
    t = np.asarray([r["t"] for r in rows])
    fig, axes = plt.subplots(len(keys), 1, figsize=(8, 1.6 * len(keys) + 0.6), sharex=True, dpi=100)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        ax.plot(t, _series(rows, k), lw=1.2)
        ax.set_ylabel(k)
        for m in marks:
            ax.axvline(rows[m]["t"], color="0.7", lw=0.6)
        for e in events:
            ax.axvline(rows[e["index"]]["t"], color="r", lw=0.9, ls="--")
        ax.grid(alpha=0.3)
    axes[0].set_title(title, fontsize=10)
    axes[-1].set_xlabel("t (step); red dashed = events, grey = overview frames")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return im


# --------------------------------------------------------------------------------------------
# Packet
# --------------------------------------------------------------------------------------------

@dataclass
class PacketBudget:
    max_images: int = 8
    max_side: int = DEFAULT_MAX_SIDE
    overview_frames: int = 9
    strip_frames: int = 8


def _x_range(rows: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    xs = [r["x"] for r in rows if r.get("x") is not None]
    if not xs:
        return (0.0, 0.0)
    lo, hi = min(xs), max(xs)
    if hi - lo < 0.5:
        mid = 0.5 * (hi + lo)
        lo, hi = mid - 0.25, mid + 0.25
    return (lo, hi)


def build_judge_packet(env_id: str, frames: Sequence[np.ndarray], rows: Sequence[Dict[str, Any]],
                       out_dir: Path, stem: str, states: Optional[Dict[str, np.ndarray]] = None,
                       budget: Optional[PacketBudget] = None) -> Dict[str, Any]:
    """Write composites + manifest for one episode; return the manifest (also saved as JSON)."""
    budget = budget or PacketBudget()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(len(frames), len(rows))
    if n == 0:
        raise ValueError("empty episode")
    rows = list(rows[:n])
    if states is not None and len(states.get("qpos", [])) >= n:
        source: FrameSource = MujocoReplaySource(frames[:n], env_id, states["qpos"], states["qvel"])
    else:
        source = FrameSource(frames[:n])
    xr = _x_range(rows)
    events = detect_events(env_id, rows)
    fall_idx = min([e["index"] for e in events if e["kind"] in ("fall", "termination")], default=n)
    gait = detect_gait(rows, end_index=fall_idx)
    keyframes = select_keyframes(env_id, rows, max_frames=budget.overview_frames)
    candidates: List[Tuple[str, Callable[[], Tuple[Any, Dict[str, Any]]]]] = []

    def ann(i: int, label: str = "", prev: Optional[int] = None):
        p = rows[prev] if prev is not None else (rows[i - 1] if i > 0 else None)
        return annotate(source.tracked(i), rows[i], p, xr, label)

    net_dx = (rows[-1]["x"] - rows[0]["x"]) if rows[0].get("x") is not None and rows[-1].get("x") is not None else None
    ep_info = f"{env_id}, {n - 1} steps" + (f", net dx={net_dx:+.2f} m" if net_dx is not None else "")

    def overview():
        idxs = [k["index"] for k in keyframes]
        tiles = [ann(i, k["reason"], prev=idxs[j - 1] if j > 0 else None) for j, (i, k) in enumerate(zip(idxs, keyframes))]
        img = tile(tiles, 3, f"OVERVIEW ({ep_info}) - key moments in time order; dx is since previous tile", budget.max_side)
        return img, {"steps": [rows[i]["t"] for i in idxs], "camera": "tracking",
                     "reasons": [k["reason"] for k in keyframes]}
    candidates.append(("overview", overview))

    def trail():
        end = min(fall_idx, n - 1) if fall_idx < n else n - 1
        span = max(8, min(n - 1, (gait["period"] or 20) * 3))
        start = max(0, end - span) if fall_idx < n else max(0, min(n - 1 - span, n // 2 - span // 2))
        idxs = sorted(set(np.linspace(start, max(start, start + span), 8, dtype=int).tolist()))
        idxs = [min(i, n - 1) for i in idxs]
        imgs, cam = source.fixed(idxs, rows)
        dx = (rows[idxs[-1]]["x"] - rows[idxs[0]]["x"]) if rows[idxs[0]].get("x") is not None else None
        title = (f"MOTION TRAIL t={rows[idxs[0]]['t']}..{rows[idxs[-1]]['t']} (fixed camera; faded=older, "
                 f"red arrow = path of the moving body)" + (f"; dx={dx:+.2f} m" if dx is not None else ""))
        return motion_trail(imgs, [rows[i]["t"] for i in idxs], title, budget.max_side), {
            "steps": [rows[i]["t"] for i in idxs], "camera": cam}
    candidates.append(("motion_trail", trail))

    def gait_strip(where: str):
        def build():
            p = gait["period"]
            if not p:
                raise ValueError("no periodic gait detected")
            lo, hi = gait["start"], min(gait["end"], n) - 1 - p
            if hi <= lo:
                raise ValueError("gait segment shorter than one period")
            s = {"early": lo, "mid": (lo + hi) // 2, "late": hi}[where]
            k = min(budget.strip_frames, max(2, p + 1))
            idxs = sorted(set(np.linspace(s, s + p, k, dtype=int).tolist()))
            tiles = [ann(i, prev=idxs[j - 1] if j > 0 else None) for j, i in enumerate(idxs)]
            title = (f"GAIT CYCLE ({where}) t={rows[idxs[0]]['t']}..{rows[idxs[-1]]['t']}: one period of "
                     f"{p} steps from {gait['signal']} autocorrelation (r={gait['confidence']}); consecutive frames")
            return tile(tiles, 4, title, budget.max_side), {"steps": [rows[i]["t"] for i in idxs], "camera": "tracking",
                                                            "period": p}
        return build
    candidates.append(("gait_mid", gait_strip("mid")))

    def chart():
        img = telemetry_chart(rows, events, [k["index"] for k in keyframes], f"TELEMETRY ({ep_info})", budget.max_side)
        return img, {"steps": [0, rows[-1]["t"]], "camera": "chart"}
    candidates.append(("telemetry_chart", chart))

    def event_clip(ev: Dict[str, Any]):
        def build():
            stride = max(1, (gait["period"] or 12) // 6)
            c = ev["index"]
            # 6 consecutive samples around the event, shifted to stay inside the episode
            # (a termination at the last step gets the 6 frames leading up to it).
            start = max(0, min(c - 3 * stride, n - 1 - 5 * stride))
            idxs = sorted(set(min(n - 1, start + k * stride) for k in range(6)))
            tiles = [ann(i, prev=idxs[j - 1] if j > 0 else None) for j, i in enumerate(idxs)]
            title = f"CLIP around {ev['kind']}: {ev['detail']} (every {stride} steps)"
            return tile(tiles, 3, title, budget.max_side), {"steps": [rows[i]["t"] for i in idxs], "camera": "tracking",
                                                            "event": ev}
        return build
    top_events = [e for e in sorted(events, key=lambda e: (e["priority"], e["index"]))
                  if e["kind"] in ("fall", "termination", "body_contact", "direction_reversal")]
    seen_idx: List[int] = []
    for e in top_events:
        if all(abs(e["index"] - s) > 6 for s in seen_idx):
            seen_idx.append(e["index"])
            candidates.append((f"clip_{e['kind']}", event_clip(e)))
        if len(seen_idx) >= 2:
            break
    candidates.insert(min(4, len(candidates)), ("gait_early", gait_strip("early")))
    candidates.append(("gait_late", gait_strip("late")))

    images: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    try:
        for kind, build in candidates:
            if len(images) >= budget.max_images:
                skipped.append({"kind": kind, "reason": "image budget"})
                continue
            try:
                img, meta = build()
            except Exception as e:
                skipped.append({"kind": kind, "reason": str(e)[:200]})
                continue
            path = out_dir / f"{stem}-judge-{len(images):02d}-{kind}.jpg"
            img.save(path, format="JPEG", quality=88)
            data = path.read_bytes()
            images.append({"id": f"img{len(images)}", "kind": kind, "path": str(path), "url": f"/videos/{path.name}",
                           "sha256": hashlib.sha256(data).hexdigest(), "size": list(img.size), **meta})
    finally:
        source.close()

    manifest = {
        "version": PACKET_VERSION, "environment_id": env_id, "episode_steps": n - 1, "x_range": list(xr),
        "net_dx": net_dx, "events": events, "gait": gait, "keyframes": keyframes, "images": images,
        "skipped": skipped, "budget": budget.__dict__,
    }
    tel_path = out_dir / f"{stem}-telemetry.json"
    tel_path.write_text(json.dumps(rows))
    manifest["telemetry_path"] = str(tel_path)
    packet_path = out_dir / f"{stem}-packet.json"
    manifest["packet_path"] = str(packet_path)
    packet_path.write_text(json.dumps(manifest, indent=1, default=float))
    return manifest


def load_packet(path_or_manifest: Any) -> Optional[Dict[str, Any]]:
    if isinstance(path_or_manifest, dict):
        return path_or_manifest
    try:
        return json.loads(Path(path_or_manifest).read_text())
    except Exception:
        return None


def caption_for(img: Dict[str, Any]) -> str:
    steps = img.get("steps") or []
    span = f"t={steps[0]}..{steps[-1]}" if steps else ""
    return f"[{img['id']}] {img['kind']} {span} camera={img.get('camera', '?')}"


def focus_clip_from_video(video_path: Path, rows: Sequence[Dict[str, Any]], start_t: int, end_t: int,
                          out_path: Path, n_frames: int = 6, max_side: int = DEFAULT_MAX_SIDE) -> Dict[str, Any]:
    """Coarse-to-fine second pass: a dense annotated clip of [start_t, end_t] read back from the MP4
    (frame i of the video is row i: frame 0 is the reset state)."""
    import imageio.v2 as imageio
    n = len(rows)
    start_t = max(0, min(n - 1, int(start_t)))
    end_t = max(start_t, min(n - 1, int(end_t)))
    idxs = sorted(set(np.linspace(start_t, end_t, n_frames, dtype=int).tolist()))
    want = set(idxs)
    got: Dict[int, np.ndarray] = {}
    reader = imageio.get_reader(str(video_path))
    try:
        for i, frame in enumerate(reader):
            if i in want:
                got[i] = frame
            if i >= end_t:
                break
    finally:
        reader.close()
    xr = _x_range(rows)
    tiles = [annotate(got[i], rows[i], rows[idxs[j - 1]] if j > 0 else None, xr)
             for j, i in enumerate(idxs) if i in got]
    img = tile(tiles, 3, f"FOCUS t={start_t}..{end_t} (dense second look)", max_side)
    img.save(out_path, format="JPEG", quality=88)
    return {"id": "focus", "kind": "focus_clip", "path": str(out_path), "steps": [rows[i]["t"] for i in idxs if i in got],
            "camera": "tracking", "sha256": hashlib.sha256(Path(out_path).read_bytes()).hexdigest()}
