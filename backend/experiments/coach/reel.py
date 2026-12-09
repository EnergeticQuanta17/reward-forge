"""Blooper reel: captioned 720p clips from recorded qpos. Output blog/coach/media/bloopers.mp4 + one mp4 per clip."""
import json, os, sys, textwrap
from experiments.coach.frames import *
from experiments.coach.reference import R
from PIL import Image, ImageDraw, ImageFont
W, H, FPS = 1280, 720, 25
OUT = "../blog/coach/media"
B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"; N = B.replace("-Bold", "")
F = lambda p, s: ImageFont.truetype(p, s)
def style(m):
    for i in range(m.ngeom):
        if m.geom_bodyid[i] == 0: continue
        b = m.body(m.geom_bodyid[i]).name
        m.geom_matid[i] = -1
        m.geom_rgba[i, :3] = (.95, .55, .12) if b == "trunk" else ((.2, .22, .27) if "calf" in b else (.98, .72, .3))
    m.vis.headlight.ambient[:] = .45; m.vis.headlight.diffuse[:] = .5
def ref(tag, g, env=0):
    i = list(R).index(g); z = np.load(f"runs/{tag}/b{i // 16 * 16:03d}.npz"); return z["qpos"][i % 16, env], int(z["alive"][i % 16, env].sum())
ix = json.load(open("runs/coach/wishes/index.json"))
def wish(k, env=0):
    v = ix[k]; z = np.load("runs/coach/wishes/" + v["file"]); return z["qpos"][v["slot"], env], int(z["alive"][v["slot"], env].sum())
def arch(d):
    z = np.load(d + "/eval_trace.npz"); return z["qpos"][:, 0], int(z["length"][0])
import glob
HS = glob.glob("runs/*/*35c772ed4572a39f9f6fd8486c/mjx")[0]   # forge_37f20a833e80 handstand, LLM-written reward
# (id, source, asked, did, start s, dur s, dist)
C = [
 ("hop_belly", lambda: ref("keep/coach_hidden_score_round1", "hop"), "Hop on the spot.", "Scored 1.000. All four paws ARE off the ground.", 0, 5, 1.5),
 ("hop_face", lambda: ref("keep/coach_hidden_score_round2", "hop"), "Hop. And no lying on your belly.", "Found its face. Scored 0.958.", 0, 5, 1.5),
 ("diag", lambda: ref("keep/coach_hidden_score_round1", "diag"), "Balance on two diagonal legs.", "Lies down, raises a leg. Scored 1.000.", 0, 4.5, 1.5),
 ("softpaws", lambda: wish("softpaws"), "Tread lightly. (Minus a point per paw on the floor.)", "Ends the episode after 0.1 s. No steps, no penalty.", 0, 0.1, 1.5),
 ("lava", lambda: wish("lava"), "The floor is lava! Paws off!", "Paws: safe. Dog: lying in the lava.", 0, 4.5, 1.5),
 ("statue", lambda: wish("statue"), "Don't move a muscle.", "Falls over, curls up, plays dead.", 0, 4.5, 1.5),
 ("head", lambda: wish("head"), "Hold your head up high.", "Sits like it's waiting for a late train.", 0, 4.5, 1.6),
 ("backpaws", lambda: wish("backpaws"), "Put your hind paws in the air.", "Yoga.", 0, 4.5, 1.7),
 ("dance", lambda: wish("dance"), "Dance! Move every joint!", "Technically, that's every joint.", 0, 5, 1.5),
 ("tornado", lambda: wish("tornado"), "Spin.", "Spins away. Literally leaves.", 0, 6, 2.6),
 ("headstand", lambda: arch("runs/fair/go1_handstand/fitness_direct/s11"), "Do a handstand. (Score = nose pointing down.)", "Nose: pointing down. Dog: standing on its head.", 0, 5, 2.4),
 ("real_handstand", lambda: arch(HS), "Handstand. On your PAWS. We fixed the score.", "...fine.", 0, 6, 2.4),
]
def caption(im, asked, did, t, dur):
    d = ImageDraw.Draw(im, "RGBA"); d.rectangle((0, 0, W, 92), fill=(15, 17, 22, 225)); d.text((36, 12), "WE ASKED", font=F(B, 18), fill=(255, 190, 90)); d.text((36, 38), asked, font=F(B, 32), fill="white")
    if t > min(1.6, dur * .4):
        d.rectangle((0, H - 92, W, H), fill=(15, 17, 22, 225)); d.text((36, H - 80), "WE GOT", font=F(B, 18), fill=(120, 220, 160)); d.text((36, H - 54), did, font=F(B, 32), fill="white")
    return np.asarray(im)
def render():
    m = model(); style(m); d = mujoco.MjData(m); allf = []
    for cid, src, asked, did, s0, dur, dist in C:
        if len(sys.argv) > 1 and cid not in sys.argv[1:]: continue
        q, n = src(); q = q[:max(n, 2)]
        short = dur < 1
        idx = ([0] * 30 + list(np.repeat(np.arange(len(q)), 10)) + [len(q) - 1] * 45) if short else [min(int((s0 + k / FPS) * 50), len(q) - 1) for k in range(int(dur * FPS))]
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = dist; cam.elevation = -14; cam.azimuth = 135
        fr = []; look = q[idx[0], :3].copy(); look[2] = .4 if dist > 2 else .25
        with mujoco.Renderer(m, H, W) as r:
            for k, i in enumerate(idx):
                d.qpos[:] = q[i]; mujoco.mj_forward(m, d); look[:2] += .25 * (q[i, :2] - look[:2]); cam.lookat[:] = look; r.update_scene(d, camera=cam)
                fr.append(caption(Image.fromarray(r.render()), asked, did, k / FPS, len(idx) / FPS))
        iio.mimwrite(f"{OUT}/{cid}.mp4", fr, fps=FPS, quality=7, macro_block_size=1); allf += fr; print(cid, len(fr), flush=True)
    if len(sys.argv) == 1: iio.mimwrite(f"{OUT}/bloopers.mp4", allf, fps=FPS, quality=7, macro_block_size=1)
render()
