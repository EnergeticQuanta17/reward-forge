"""Population PPO: train N policies on N reward programs at once, N*M Go1s in one physics batch. Compiles ONCE.

Hyper-parameters = Playground's Go1Footstand PPO config, except each policy gets M envs (not 8192) and `minibatches`."""
from __future__ import annotations

import functools
import time
from typing import Any, Dict, List

import numpy as np

from .vm import NF, compile_reward, run_vm


class Population:
    def __init__(self, n: int = 16, m: int = 512, minibatches: int = 8, updates: int = 4, unroll: int = 20,
                 eval_envs: int = 8, horizon: int = 500, iters_per_chunk: int = 20):
        import jax
        import jax.numpy as jnp
        import optax
        from brax.training.acme import running_statistics as rs, specs
        from brax.training.agents.ppo import losses, networks
        from brax.training.types import Transition
        from mujoco_playground._src.wrapper import wrap_for_brax_training
        from .trickenv import make_env
        self.n, self.m, self.T, self.E, self.horizon, self.chunk = n, m, unroll, eval_envs, horizon, iters_per_chunk
        self.jax = jax
        base = make_env(n * m)
        self.mj_model, self.dt = base.mj_model, float(base.dt)
        env = wrap_for_brax_training(base, episode_length=500, action_repeat=1)
        from brax.envs.wrappers.training import VmapWrapper
        eenv = VmapWrapper(make_env(n * eval_envs))
        net = networks.make_ppo_networks(base.observation_size, base.action_size,
                                         preprocess_observations_fn=rs.normalize,
                                         policy_hidden_layer_sizes=(512, 256, 128),
                                         value_hidden_layer_sizes=(512, 256, 128), policy_obs_key="state",
                                         value_obs_key="privileged_state")
        mk = networks.make_inference_fn(net)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-4))
        loss = functools.partial(losses.compute_ppo_loss, ppo_network=net, entropy_cost=1e-2, discounting=0.97,
                                 reward_scaling=1.0, gae_lambda=0.95, clipping_epsilon=0.3)
        grad = jax.grad(loss, has_aux=True)
        split = lambda x: x.reshape((n, -1) + x.shape[1:])          # [N*M,...] -> [N,M,...]
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        tm = jax.tree_util.tree_map
        obs_spec = {k: specs.Array(tuple(np.atleast_1d(v)), jnp.dtype("float32"))
                    for k, v in base.observation_size.items()}

        def init_one(key):
            k1, k2 = jax.random.split(key)
            p = losses.PPONetworkParams(policy=net.policy_network.init(k1), value=net.value_network.init(k2))
            return p, opt.init(p), rs.init_state(obs_spec)

        def iteration(carry, key, prog):
            (params, ost, norm), st = carry
            k_act, k_sgd = jax.random.split(key)

            def act(st, k):
                obs = tm(split, st.obs)
                a, ex = jax.vmap(lambda nr, pp, o, kk: mk((nr, pp))(o, kk))(norm, params.policy, obs,
                                                                          jax.random.split(k, n))
                ns = env.step(st, flat(a))
                tr = dict(obs=obs, action=a, ex=ex, feat=split(ns.info["feat"]), done=split(ns.done),
                          trunc=split(ns.info["truncation"]), nobs=tm(split, ns.obs))
                return ns, tr

            st, tr = jax.lax.scan(act, st, jax.random.split(k_act, self.T))
            tr = tm(lambda x: jnp.moveaxis(x, 0, 2), tr)             # [N, M, T, ...]
            rew = jax.vmap(run_vm)(prog["code"], prog["consts"], prog["scale"], tr["feat"].reshape(n, -1, NF))
            rew = rew.reshape(n, m, self.T)
            # Brax convention: discount = 1 - done (a time-limit end is masked by `truncation`)
            data = Transition(observation=tr["obs"], action=tr["action"], reward=rew, discount=1 - tr["done"],
                              next_observation=tr["nobs"], extras={"policy_extras": tr["ex"],
                                                                   "state_extras": {"truncation": tr["trunc"]}})

            def learn(params, ost, norm, data, key):
                norm = rs.update(norm, data.observation)

                def epoch(c, k):
                    kp, kl = jax.random.split(k)
                    perm = jax.random.permutation(kp, m)
                    mb = tm(lambda x: x[perm].reshape((minibatches, -1) + x.shape[1:]), data)

                    def step(c, x):
                        p, o = c
                        d, kk = x
                        g, _ = grad(p, norm, d, kk)
                        u, o = opt.update(g, o)
                        return (optax.apply_updates(p, u), o), None
                    return jax.lax.scan(step, c, (mb, jax.random.split(kl, minibatches)))[0], None
                (params, ost), _ = jax.lax.scan(epoch, (params, ost), jax.random.split(key, updates))
                return params, ost, norm
            ts = jax.vmap(learn)(params, ost, norm, data, jax.random.split(k_sgd, n))
            return (ts, st), rew.mean((1, 2))

        @jax.jit
        def reset(key, tc, nofall):
            st = env.reset(jax.random.split(key, n * m))
            st.info["tc"], st.info["nofall"] = jnp.repeat(tc, m), jnp.repeat(nofall, m)
            return st

        @jax.jit
        def train_chunk(ts, st, key, prog):
            (ts, st), r = jax.lax.scan(lambda c, k: iteration(c, k, prog), (ts, st),
                                       jax.random.split(key, iters_per_chunk))
            return ts, st, r[-1]

        @jax.jit
        def evaluate(ts, key, tc, nofall):
            params, _, norm = ts
            st = eenv.reset(jax.random.split(key, n * eval_envs))
            st.info["tc"], st.info["nofall"] = jnp.repeat(tc, eval_envs), jnp.repeat(nofall, eval_envs)

            def f(c, _):
                st, alive = c
                a = jax.vmap(lambda nr, pp, o: mk((nr, pp), deterministic=True)(o, None)[0])(
                    norm, params.policy, tm(split, st.obs))
                ns = eenv.step(st, flat(a))
                alive2 = alive * (1 - ns.done)
                return (ns, alive2), (ns.info["feat"], alive, ns.data.qpos)
            _, (feat, alive, qpos) = jax.lax.scan(f, (st, jnp.ones(n * eval_envs)), None, horizon)
            r = lambda x: jnp.moveaxis(x, 0, 1).reshape((n, eval_envs, horizon) + x.shape[2:])
            return r(feat), r(alive), r(qpos)

        self._init = jax.jit(jax.vmap(init_one))
        self._reset, self._chunk, self._eval = reset, train_chunk, evaluate

    def run(self, programs: List[Dict[str, np.ndarray]], steps: int, seed: int = 0, tc=None, nofall=None,
            on_chunk=None) -> Dict[str, Any]:
        """programs: up to N compiled rewards (padded by repeating). steps = env steps per policy."""
        jax, np_ = self.jax, np
        k = len(programs)
        assert 1 <= k <= self.n
        idx = [i % k for i in range(self.n)]
        prog = {f: np_.stack([programs[i][f] for i in idx]) for f in programs[0]}
        ext = lambda v: np_.array([float((v or [0] * k)[i]) for i in idx], np_.float32)
        tc, nofall = ext(tc), ext(nofall)
        key = jax.random.PRNGKey(seed)
        key, k1, k2, k3 = jax.random.split(key, 4)
        t0 = time.time()
        ts = self._init(jax.random.split(k1, self.n))
        st = self._reset(k2, tc, nofall)
        per = self.m * self.T * self.chunk
        chunks = max(1, -(-steps // per))
        for c in range(chunks):
            key, kk = jax.random.split(key)
            ts, st, r = self._chunk(ts, st, kk, prog)
            if on_chunk:
                on_chunk(c + 1, chunks, np_.asarray(r), ts)
        r = np_.asarray(r)
        t1 = time.time()
        feat, alive, qpos = (np_.asarray(x) for x in self._eval(ts, k3, tc, nofall))
        self.last_ts = ts
        return {"feat": feat[:self.n], "alive": alive, "qpos": qpos, "idx": idx, "train_reward": r,
                "steps": chunks * per, "train_s": t1 - t0, "eval_s": time.time() - t1}
