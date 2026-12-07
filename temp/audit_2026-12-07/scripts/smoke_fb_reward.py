# ruff: noqa: I001, E402
import sys

sys.path.insert(0, '/home/charles/Robotic-Arm-FB-CPR/src')

import mujoco
import torch
from environment import SO101LiftEnv  # pyright: ignore[reportMissingImports]
from latent_search.so101_latent_search import hold_signal  # pyright: ignore[reportMissingImports]

env=SO101LiftEnv(render_mode=None,reward_type='dense',control_mode='delta_end_effector',fb_train=True,evaluate=True,forced_cube_pos_idx=0,forced_cube_focus_idx=0)
obs,_info=env.reset(seed=0)
print('obs shape',obs.shape)
print('dynamic_goal_pos',env.dynamic_goal_pos)
print('object_start_height',env.object_start_height)
print('cube_focus_idx',env.cube_focus_idx)
obs_t=torch.zeros((4,65),dtype=torch.float32)
obs_t[0,31]=0.22
obs_t[1,49]=0.22
obs_t[2,31]=0.22
obs_t[3,31]=0.12
obs_t[3,49]=0.22
focus=torch.tensor([[0],[1],[1],[0]])
pos=torch.zeros((4,1))
out=env._compute_fb_reward(obs_t,None,None,focus,pos,0)
vals=[round(float(x),4) for x in out.reshape(-1)]
print('fb_reward focus A/B test',vals)
print('expected approx [1.0, 1.0, 0.1108, 0.3679]')
assert abs(vals[0]-1.0)<0.002
assert abs(vals[1]-1.0)<0.002
assert abs(vals[2]-0.1108)<0.002
assert abs(vals[3]-0.3679)<0.002
out2=env._compute_fb_reward(obs_t,None,None,focus,torch.zeros((4,1)),1)
vals2=[round(float(x),4) for x in out2.reshape(-1)]
print('fb_reward pos_mask target=1 on pos=0 rows',vals2)
assert all(v==0.0 for v in vals2)
adr=int(env.model.jnt_qposadr[env.cube_a_jnt_id])
def set_cube(p):
 env.data.qpos[adr:adr+3]=p
 env.data.qpos[adr+3:adr+7]=[1,0,0,0]
 mujoco.mj_forward(env.model,env.data)

goal=env.dynamic_goal_pos.copy()
set_cube(goal)
print('cube at goal: soft',round(hold_signal(env),4),'strict',hold_signal(env,strict=True))
assert hold_signal(env,strict=True)==1.0
low=goal.copy()
low[2]=float(env.object_start_height)
set_cube(low)
print('cube at start height: soft',round(hold_signal(env),4),'strict',hold_signal(env,strict=True))
assert hold_signal(env,strict=True)==0.0
side=goal.copy()
side[0]+=0.25
set_cube(side)
print('cube at goal height but +0.25m in x: soft',round(hold_signal(env),4),'strict',hold_signal(env,strict=True))
print('PASS smoke_fb_reward')
env.close()
