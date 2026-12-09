"""Go1 'tricks' env: Playground's Handstand class (stands on 4 feet at reset) with no task of its own.
info["feat"] = features for the reward VM (computed BEFORE auto-reset); info["tc"] = end the episode on thigh/calf contact
with the floor of the hind legs (Footstand rule); flipping over (up_z < -0.25) always ends it unless info["nofall"]."""
from __future__ import annotations


def make_env(num_envs: int):
    import jax
    import jax.numpy as jnp
    from mujoco_playground._src.locomotion.go1 import handstand as H
    from rewards.state_schema_mjx import build_extractor
    from gpu_worker.envs import silence_warp_overflow
    from .vm import VARS

    class Tricks(H.Footstand):
        def _feat(self, data, info, action, t):
            s = self._extract(data, None, info, 0.02)
            parts = [jnp.reshape(jnp.asarray(s[n], jnp.float32), (-1,)) for n, _ in VARS]
            return jnp.concatenate(parts + [action.astype(jnp.float32), jnp.reshape(t, (1,)).astype(jnp.float32)])

        def reset(self, rng):
            st = super().reset(rng)
            st.info["tc"] = jnp.zeros(())
            st.info["nofall"] = jnp.zeros(())
            st.info["feat"] = self._feat(st.data, st.info, jnp.zeros(12), jnp.zeros(()))
            return st.replace(metrics={})

        def step(self, state, action):
            data = H.mjx_env.step(self.mjx_model, state.data, state.data.ctrl + action * self._config.action_scale,
                                  self.n_substeps)
            contact = jnp.array([data.sensordata[self._mj_model.sensor_adr[s]] > 0
                                 for s in self._fullcollision_floor_found_sensor])
            info = state.info
            obs = self._get_obs(data, info, contact)
            # knees (calf body origins) or belly on the floor end the episode: without this, "hop" and "balance on two
            # legs" were both solved by lying down with the paws in the air (job 319, runs/coach/ref)
            # round 2 (runs/coach/ref2): it then balanced on its FACE instead. So: any knee, hip or trunk/head corner.
            corners = data.qpos[2] + (data.xmat[self._trunk].reshape(3, 3) @ self._box)[2]
            down = (jnp.any(data.xpos[self._knees, 2] < 0.05) | jnp.any(data.xpos[self._hips, 2] < 0.065)
                    | jnp.any(corners < 0.035))
            fall = ((self.get_upvector(data)[-1] < -0.25) | down) & (info["nofall"] < 0.5)
            bad = jnp.any(jnp.isnan(data.qpos)) | jnp.any(jnp.isnan(data.qvel))
            done = (fall | (jnp.any(contact) & (info["tc"] > 0.5)) | bad).astype(jnp.float32)
            info["step"] += 1
            info["last_act"] = action
            t = info["steps"] + 1 if "steps" in info else info["step"]
            info["feat"] = jnp.nan_to_num(self._feat(data, info, action, jnp.asarray(t)))
            return state.replace(data=data, obs=obs, reward=jnp.zeros(()), done=done)

    cfg = H.default_config()
    env = Tricks(config=cfg, config_overrides={"naconmax": 30 * num_envs})
    env._extract = build_extractor("Playground-Go1Footstand", env.mj_model)
    import numpy as np
    env._knees = np.array([env.mj_model.body(f"{l}_calf").id for l in ("FR", "FL", "RR", "RL")])
    env._hips = np.array([env.mj_model.body(f"{l}_thigh").id for l in ("FR", "FL", "RR", "RL")])
    env._trunk = env.mj_model.body("trunk").id
    env._box = np.array([[x, y, z] for x in (-0.24, 0.0, 0.3) for y in (-0.06, 0.06) for z in (-0.06, 0.06)], np.float32).T
    silence_warp_overflow(env)
    return env
