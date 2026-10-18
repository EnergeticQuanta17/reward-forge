"""Build tracked, version-pinned RL references from installed Gymnasium source.
Run: backend/venv/bin/python scripts/generate_environment_reference.py
No network requests. See docs/environment-reference/README.md for the schema contract.
"""
import ast
import hashlib
import json
import re
from pathlib import Path
import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'frontend/public/environment-reference'
CONFIG = ROOT / 'frontend/src/config/environment-reference.json'
ENVIRONMENTS = json.loads((ROOT / 'frontend/src/config/environment-algorithm-compatibility.json').read_text())['environments']

def var(index, name, description='', unit='dimensionless'):
    return dict(index=index, name=name, description=description or name, unit=unit)

OVERRIDES = {
 'Pendulum-v1': [var(0,'Upright alignment','Cosine of the angle: +1 is upright, 0 is horizontal, −1 is hanging down.'),var(1,'Angle direction','Sine of the angle. Together with upright alignment it describes the angle; it is not an angle in radians.'),var(2,'Rotation speed','Angular velocity of the pendulum. Squaring this value penalizes fast rotation in either direction.','rad/s')],
 'LunarLander-v3': [var(i,n,d,u) for i,n,d,u in [
 (0,'Horizontal position','Scaled horizontal displacement from the landing pad center. Zero is centered.','scaled position'),(1,'Vertical position','Scaled height relative to the landing pad.','scaled position'),(2,'Horizontal velocity','Scaled horizontal speed; not raw meters per second.','scaled velocity'),(3,'Vertical velocity','Scaled vertical speed; negative means descending.','scaled velocity'),(4,'Body angle','Rotation of the lander; zero is upright.','rad'),(5,'Rotation speed','Angular velocity multiplied by 0.4; multiply this observation by 2.5 for rad/s.','scaled rad/s'),(6,'Left leg contact','1 when the left leg touches ground, otherwise 0.','boolean'),(7,'Right leg contact','1 when the right leg touches ground, otherwise 0.','boolean')]],
 'BipedalWalker-v3': [var(i,n,d,u) for i,n,d,u in [
 (0,'Hull angle','Angle of the hull from horizontal.','rad'),(1,'Hull rotation speed','Hull angular velocity multiplied by 2 / FPS.','normalized speed'),(2,'Horizontal speed','Horizontal hull velocity scaled by 0.3 × (VIEWPORT_W / SCALE) / FPS.','normalized speed'),(3,'Vertical speed','Vertical hull velocity scaled by 0.3 × (VIEWPORT_H / SCALE) / FPS.','normalized speed'),
 (4,'First hip angle','First hip joint angle.','rad'),(5,'First hip speed','First hip speed divided by SPEED_HIP.','normalized speed'),(6,'First knee angle','First knee joint angle plus 1.','offset rad'),(7,'First knee speed','First knee speed divided by SPEED_KNEE.','normalized speed'),(8,'First leg contact','1 when the first leg touches the ground.','boolean'),(9,'Second hip angle','Second hip joint angle.','rad'),(10,'Second hip speed','Second hip speed divided by SPEED_HIP.','normalized speed'),(11,'Second knee angle','Second knee joint angle plus 1.','offset rad'),(12,'Second knee speed','Second knee speed divided by SPEED_KNEE.','normalized speed'),(13,'Second leg contact','1 when the second leg touches the ground.','boolean')]] + [var(i,f'Lidar beam {i-13}','Fraction of the beam length before the closest terrain intersection; 1 means no hit.') for i in range(14,24)],
 'CarRacing-v3': [dict(index=0,end=27647,name='RGB image pixels',description='96 × 96 × 3 top-down image, flattened in row, column, RGB order. Index = (row × 96 + column) × 3 + channel; channels 0/1/2 are red/green/blue. Pixels are not speed or position sensors.',unit='8-bit channel')],
 'FrozenLake-v1': [var(0,'Encoded lake tile','One integer: row × map width + column. Default 4 × 4 map. Tile type and map layout determine holes and goal; an increasing ID does not necessarily mean progress.','tile ID')],
 'CliffWalking-v1': [var(0,'Encoded grid cell','One integer: row × 12 + column on a 4 × 12 grid. Start is 36, goal is 47. Entering the cliff (37–46) returns to start with −100 reward.','cell ID')],
 'Taxi-v3': [var(0,'Encoded taxi state','One integer: ((taxi_row × 5 + taxi_col) × 5 + passenger_location) × 4 + destination. Passenger: 0 R, 1 G, 2 Y, 3 B, 4 in taxi. Destination: 0 R, 1 G, 2 Y, 3 B. This is an ID, not distance.','state ID')],
 'Blackjack-v1': [var(0,'Player sum','Current hand total, including usable ace as 11 when possible.','card total'),var(1,'Dealer visible card','Dealer face-up value: ace = 1, face cards = 10.','card value'),var(2,'Usable ace','1 if player has an ace that can count as 11 without busting, otherwise 0.','boolean')],
}
ACTION_CHOICES = {
 'CartPole-v1':['Push cart left','Push cart right'], 'MountainCar-v0':['Accelerate left','No acceleration','Accelerate right'], 'Acrobot-v1':['Torque −1','Torque 0','Torque +1'], 'LunarLander-v3':['No engine','Left orientation engine','Main engine','Right orientation engine'], 'FrozenLake-v1':['Left','Down','Right','Up'], 'CliffWalking-v1':['Up','Right','Down','Left'], 'Taxi-v3':['South','North','East','West','Pick up','Drop off'], 'Blackjack-v1':['Stick','Hit'],
}
ACTION_OVERRIDES = {
 'Pendulum-v1':[var(0,'Applied torque','Positive torque rotates counterclockwise; negative torque rotates clockwise.','N·m')],
 'CarRacing-v3':[var(0,'Steering','−1 left, +1 right.'),var(1,'Gas','0 no gas, 1 full gas.'),var(2,'Brake','0 no braking, 1 full braking.')],
 'BipedalWalker-v3':[var(i,n,'Signed motor command controls joint speed and torque magnitude; magnitude is clipped to 1.','normalized command') for i,n in enumerate(['First hip motor','First knee motor','Second hip motor','Second knee motor'])],
}
EXAMPLES = {
 'Pendulum-v1':[dict(name='Smooth upright balance',expression='obs[0] - 0.05 * obs[2] ** 2 - 0.01 * action[0] ** 2',description='Favor upright alignment while penalizing rotation speed and torque in either direction.'),dict(name='Improve upright alignment',expression='obs[0] - prev_obs[0]',description='Positive when this step moves closer to upright; negative when it moves away.')],
 'CartPole-v1':[dict(name='Centered upright pole',expression='-abs(obs[0]) - 2 * abs(obs[2])',description='Penalize distance from the center and pole tilt. This is an additional shaping term, not the task reward.')],
}

def clean(value):
    if isinstance(value, (np.integer,np.floating)): value=value.item()
    if isinstance(value,float) and not np.isfinite(value): return '-inf' if value<0 else 'inf'
    return value

def space(s):
    result={'type':type(s).__name__, 'shape':list(s.shape or ()), 'dtype':str(s.dtype)}
    if isinstance(s,gym.spaces.Box):
        low=s.low.flatten(); high=s.high.flatten()
        result.update(size=int(low.size),low=[clean(x) for x in low] if low.size<400 else [clean(low.min())],high=[clean(x) for x in high] if high.size<400 else [clean(high.max())],boundsBroadcast=low.size>=400)
    elif isinstance(s,gym.spaces.Discrete): result.update(size=1,n=int(s.n),start=int(s.start))
    elif isinstance(s,gym.spaces.Tuple): result.update(size=len(s.spaces),components=[space(x) for x in s.spaces])
    return result

def tables(text):
    """Only the first observation/action table; subsequent XML tables are not indices."""
    result=[]; started=False
    for line in text.splitlines():
        cells=[c.strip().strip('`') for c in line.strip().split('|')[1:-1]]
        if len(cells)>=4 and cells[0].lower()=='num': started=True; continue
        if not started: continue
        if not line.strip().startswith('|'): break
        if cells and cells[0].isdigit():
            unit=cells[-1] if len(cells)>=7 else 'dimensionless'
            result.append(var(int(cells[0]),cells[1],cells[1],unit))
    return result

def sections(doc):
    parts=re.split(r'^##\s+(.+?)\s*$',doc,flags=re.M)
    return {parts[i].strip().rstrip(':'):parts[i+1].strip() for i in range(1,len(parts)-1,2)}

def bounds(vars, s):
    for v in vars:
        i=v['index']; v['range']='See space definition'
        if s['type']=='Box':
            lo=s['low'][0 if s['boundsBroadcast'] else i]; hi=s['high'][0 if s['boundsBroadcast'] else i]
            v['range']=f'{lo} to {hi}'
        elif s['type']=='Discrete': v['range']=f"{s['start']} to {s['start']+s['n']-1}"
        elif s['type']=='Tuple':
            item=s['components'][i]; v['range']=f"{item.get('start',0)} to {item.get('start',0)+item.get('n',1)-1}"
        # Source describes quaternion components as radians in some tables; quaternion components are unitless.
        if 'orientation of the torso' in v['name']: v['unit']='quaternion component (dimensionless)';v['description']+=' Quaternion component; not an Euler angle.'
        if 'angular velocity' in v['name'].lower() and v['unit']=='angle (rad)': v['unit']='rad/s'


def build():
    OUT.mkdir(parents=True,exist_ok=True); catalog={}
    for id, project in ENVIRONMENTS.items():
        if id=='simple_spread_v3': continue
        spec=gym.spec(id); module, cls=spec.entry_point.split(':'); source_path=Path(gym.__file__).parent.parent/(module.replace('.','/')+'.py'); source=source_path.read_text(); tree=ast.parse(source); node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls); doc=ast.get_docstring(node); sec=sections(doc)
        env=gym.make(id); obs,info=env.reset(seed=42); os=space(env.observation_space); ac=space(env.action_space); env.close()
        ov=OVERRIDES.get(id,tables(sec.get('Observation Space','')))
        if id=='Ant-v5': ov.append(dict(index=27,end=104,name='External contact forces',description='13 bodies × 6 components in body order (world body excluded): force x/y/z, torque x/y/z. See body IDs in the full reference.',unit='N / N·m'))
        if id in ['Humanoid-v5','HumanoidStandup-v5']:
            for start,end,name,description,unit in [(45,174,'Body inertia','13 bodies × 10 inertia, mass offset and mass components. See body IDs in the full reference.','mixed inertia / mass'),(175,252,'Body center-of-mass velocities','13 bodies × 6 spatial velocity components, in MuJoCo cvel order.','mixed angular / linear speed'),(253,269,'Actuator forces','17 joint actuator force components, excluding the six free-root degrees of freedom.','generalized force'),(270,347,'External contact forces','13 bodies × 6 force x/y/z and torque x/y/z components.','N / N·m')]: ov.append(dict(index=start,end=end,name=name,description=description,unit=unit))
        if id=='CartPole-v1':
            for v,unit in zip(ov,['m','m/s','rad','rad/s']):v['unit']=unit
        if id=='Acrobot-v1':
            for v in ov:
                v['unit']='rad/s' if v['index']>=4 else 'dimensionless'
        if id=='MountainCar-v0':
            for v,unit in zip(ov,['position units','position units/step']):v['unit']=unit
        bounds(ov,os)
        covered={i for v in ov for i in range(v['index'],v.get('end',v['index'])+1)}
        if covered != set(range(os['size'])): raise ValueError(f'{id}: observation coverage missing {set(range(os["size"]))-covered}, extra {covered-set(range(os["size"]))}')
        av=ACTION_OVERRIDES.get(id,tables(sec.get('Action Space','')))
        if ac['type']=='Discrete': av=[var(0,'Action choice','One action ID, not one variable per choice. '+ '; '.join(f'{i}: {n}' for i,n in enumerate(ACTION_CHOICES[id])),'action ID')]
        if len(av)!=ac['size']: raise ValueError(f'{id}: action coverage {len(av)} != {ac["size"]}')
        bounds(av,ac)
        constructor=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        params={arg.arg:ast.unparse(default) for arg,default in zip(constructor.args.args[-len(constructor.args.defaults):],constructor.args.defaults)}
        params.update({arg.arg:ast.unparse(default) if default else 'required' for arg,default in zip(constructor.args.kwonlyargs,constructor.args.kw_defaults)})
        title=f'{id} — environment reference'; file=f'{id}.md'; url=project['documentationUrl']
        methods='\n\n'.join(ast.get_source_segment(source,n) for n in node.body if isinstance(n,ast.FunctionDef) and n.name in ['_get_obs','step','reset','reset_model'])
        (OUT/file).write_text(f'# {title}\n\nSource: [official documentation]({url}); installed Gymnasium {gym.__version__}, `{spec.entry_point}`. Source SHA-256: `{hashlib.sha256(source.encode()).hexdigest()}`. Generated 2026-10-02. Default construction and seeded reset verified; training performance is not verified.\n\nThis is the default raw environment. Wrappers, constructor options, XML assets, and library upgrades may change layouts. The schema catalog records actual registered spaces; narrative below preserves the upstream version-pinned documentation. Observation bounds are not necessarily termination thresholds or reachable physical extrema.\n\n## Registered runtime contract\n\n```json\n{json.dumps(dict(observation=os,action=ac,maxEpisodeSteps=spec.max_episode_steps,rewardThreshold=spec.reward_threshold,registrationKwargs=spec.kwargs,constructorDefaults=params),indent=2)}\n```\n\n'+doc+'\n\n## Implementation details for reproducibility\n\nThe following version-pinned methods provide exact observation packing, reward math, info keys, reset sampling and termination logic when prose is abbreviated. Source is MIT licensed; see [LICENSE-Gymnasium.txt](LICENSE-Gymnasium.txt).\n\n```python\n'+methods+'\n```\n')
        catalog[id]=dict(id=id,name=project['name'],category=project['category'],summary=project['description'],source=dict(package='gymnasium',version=gym.__version__,url=url,entryPoint=spec.entry_point,sha256=hashlib.sha256(source.encode()).hexdigest(),checked='2026-10-02',status='default reset verified'),documentationPath=f'/environment-reference/{file}',observation=dict(space=os,variables=ov),action=dict(space=ac,variables=av),reward=dict(description=sec.get('Rewards',sec.get('Reward','See full reference.'))),episode=dict(maxSteps=spec.max_episode_steps,rewardThreshold=spec.reward_threshold,startingState=sec.get('Starting State','See reset implementation in full reference.'),termination=sec.get('Episode End',sec.get('Episode Termination','See step implementation in full reference.')),truncation=sec.get('Episode Truncation',f'Registered TimeLimit: {spec.max_episode_steps} steps.')),parameters=dict(defaults=params,registration=spec.kwargs),examples=EXAMPLES.get(id,[]),layoutNotes='Default raw observation/action only. Changed constructor options, wrappers or XML models require a new layout. obs is after the current action; prev_obs is before it. At the first step prev_obs is the reset observation. Box bounds may be conservative rather than physical limits.',compatibleAlgorithms=project['compatibleAlgorithms'])
    # Optional multi-agent dependency is deliberately not represented as locally verified.
    id='simple_spread_v3'; project=ENVIRONMENTS[id]; url='https://mpe2.farama.org/environments/simple_spread/'
    ov=[var(0,'Own x velocity','Agent horizontal velocity.','world units/step'),var(1,'Own y velocity','Agent vertical velocity.','world units/step'),var(2,'Own x position','Agent absolute horizontal position.','world units'),var(3,'Own y position','Agent absolute vertical position.','world units')]
    for i in range(4,10): ov.append(var(i,f'Landmark {(i-4)//2+1} relative {"x" if i%2==0 else "y"}','Landmark position minus this agent position.','world units'))
    for i in range(10,14): ov.append(var(i,f'Other agent {(i-10)//2+1} relative {"x" if i%2==0 else "y"}','Other agent position minus this agent position.','world units'))
    for i in range(14,18): ov.append(var(i,f'Other agent {(i-14)//2+1} communication channel {(i-14)%2}','Communication channel value; default agents are silent.'))
    for v in ov:v['range']='-inf to inf'
    reward='Global reward is negative summed nearest-agent distances to landmarks; local collision penalty is −1 per collision. local_ratio weights local reward; 1 − local_ratio weights global reward.'
    notes='Default N=3 per-agent layout only. MPE2 / PettingZoo dependency is not installed here; this source-backed reference is not runtime verified. Agent dictionaries require per-agent handling; the single-agent Gym reward wrapper must not be assumed compatible. N, neighborhood options or API migration may change the layout.'
    av=[var(0,'Movement choice','0 no action; 1 left; 2 right; 3 down; 4 up. Continuous mode instead uses five values in [0,1].','action ID')];av[0]['range']='0 to 4'
    record=dict(id=id,name=project['name'],category=project['category'],summary=project['description'],source=dict(package='pettingzoo.mpe (legacy identifier)',version='1.24.3 source; not installed',sourceUrl='https://github.com/Farama-Foundation/PettingZoo/blob/1.24.3/pettingzoo/mpe/simple_spread/simple_spread.py',url=url,checked='2026-10-02',status='documentation only; dependency unavailable'),documentationPath=f'/environment-reference/{id}.md',observation=dict(space=dict(type='Box',shape=[18],size=18,dtype='float32',low=['-inf'],high=['inf'],boundsBroadcast=True),variables=ov),action=dict(space=dict(type='Discrete',shape=[],size=1,n=5,start=0,dtype='int64'),variables=av),reward=dict(description=reward),episode=dict(maxSteps=25,startingState='Agent and landmark positions sampled uniformly in [-1,1] per axis; velocities and communication initialized to zero.',termination='Default task runs to the cycle limit. Optional MPE2 success termination changes this.',truncation='max_cycles=25 by default.'),parameters=dict(defaults=dict(N=3,local_ratio=0.5,max_cycles=25,continuous_actions=False,render_mode=None),registration={}),layoutNotes=notes,examples=[],compatibleAlgorithms=project['compatibleAlgorithms'])
    catalog[id]=record
    (OUT/f'{id}.md').write_text(f'# {id}\n\n[Official MPE2 reference]({url}), accessed 2026-10-02.\n\n{notes}\n\n## Task and reward\n\n{reward}\n\n## Default per-agent inputs\n\n'+ '\n'.join(f'- `obs[{v["index"]}]`: {v["name"]}. {v["description"]}' for v in ov)+ '\n\n## Actions and lifecycle\n\n'+av[0]['description']+' Episodes default to 25 cycles, each containing one step per agent. Default N=3, local_ratio=0.5, continuous_actions=False. Central state is 54 values. The current upstream package is MPE2; the Studio identifier retains the legacy PettingZoo name. Check installed version before using newer curriculum, rescaling, success termination or neighborhood options.\n')
    with (OUT/f'{id}.md').open('a') as page:
        page.write("""
## Source version and API boundary

The default layout is grounded in the [PettingZoo 1.24.3 scenario source](https://github.com/Farama-Foundation/PettingZoo/blob/1.24.3/pettingzoo/mpe/simple_spread/simple_spread.py). It is a source inspection, not a local runtime check. The linked MPE2 site describes the current successor; newer options are not part of the pinned legacy constructor.

## Observation packing and configuration

For general N, each agent observes 2 own velocity values, 2 own position values, 2N landmark offsets, 2(N−1) other-agent offsets and 2(N−1) communication values. Total per-agent size is 6N, and concatenating all agent observations gives 6N² central-state values. Relative positions are in this agent's frame; they are not absolute world coordinates. Other agents retain world-list order, skipping the observing agent; a slot is not a globally fixed agent ID. Default agents are silent, so their communication features are zero. A different N requires rebuilding the layout.

## Parameter reference

- N (default 3): agent and landmark count; changes observation and central-state sizes.
- local_ratio (default 0.5): valid in [0,1]; sets collision versus global distance weighting. It does not change the observation layout.
- max_cycles (default 25): count complete world cycles, not single AEC turns. Each agent acts once per cycle.
- continuous_actions (default False): switches from a movement ID to five nonnegative action channels. This changes action[0]'s meaning and the action shape.
- render_mode (default None): presentation setting, not a reward signal.

## Reset, reward and collision details

Seed reset for repeatability; agent and landmark positions start independently in [−1,1] in each axis. Initial velocities and communication are zero. Agents collide, landmarks do not move. Default agent radius is 0.15; two agents collide when center distance is below the sum of radii. Self-collisions are excluded from task reward. Global coverage is based on each landmark's nearest agent; it is not based on one fixed agent-landmark assignment. local_ratio changes the balance of these terms.

## Reusable integration contract

AEC integrations must respect agent selection, accumulated rewards and dead-agent steps. Parallel integrations use dictionaries keyed by agent ID. Store the API type, agent order, N, constructor parameters and effective space alongside each run. An agent's observation is not the central state. The single-agent formula language currently accepts numeric arrays and scalars; per-agent shaping needs an explicit adapter before this reference can be used to apply formulas to a multi-agent run.

Constructor options added by MPE2, including curriculum, neighbor filtering or success termination, need their own version-specific layout and lifecycle verification. Do not silently apply the legacy reference to those variants.
""")
    CONFIG.write_text(json.dumps(dict(schemaVersion=1,generatedWith=f'gymnasium {gym.__version__}',environments=catalog),indent=2,ensure_ascii=False)+'\n')
    license_path=next(Path(gym.__file__).parent.parent.glob('gymnasium-*.dist-info/licenses/LICENSE'))
    (OUT/'LICENSE-Gymnasium.txt').write_text(license_path.read_text())
    print(f'Generated {len(catalog)} environment references with complete default observation/action coverage.')

if __name__=='__main__':build()
