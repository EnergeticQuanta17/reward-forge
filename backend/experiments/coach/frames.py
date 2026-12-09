import os,sys; os.environ["MUJOCO_GL"]="egl"; sys.path.insert(0,os.getcwd())
import numpy as np, mujoco, imageio.v2 as iio
from mujoco_playground._src.locomotion.go1 import go1_constants as c
from mujoco_playground._src.locomotion.go1 import base
from mujoco_playground._src import mjx_env
_m=None
def model():
    global _m
    if _m is None:
        _m=mujoco.MjModel.from_xml_string(c.FULL_FLAT_TERRAIN_XML.read_text(),assets=base.get_assets())
        _m.vis.global_.offwidth=1280;_m.vis.global_.offheight=1280
    return _m
def shots(Q,ts,w=240,h=200,az=135,el=-18,dist=1.6):
    m=model();d=mujoco.MjData(m);cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING;cam.trackbodyid=1;cam.distance=dist;cam.azimuth=az;cam.elevation=el
    out=[]
    with mujoco.Renderer(m,h,w) as r:
        for t in ts:
            d.qpos[:]=Q[t];mujoco.mj_forward(m,d);r.update_scene(d,camera=cam);out.append(r.render().copy())
    return out
def sheet(Qs,path,k=6):
    rows=[np.concatenate(shots(Q,np.linspace(0,len(Q)-1,k).astype(int)),1) for Q in Qs]
    iio.imwrite(path,np.concatenate(rows,0))
