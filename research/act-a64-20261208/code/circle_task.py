"""Fixed-goal, fixed-radius Push-T with exact geometric finger clearance."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','0')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'expert_v3'),str(ROOT/'src'),str(ROOT.parent/'PJ7_REPRO_SOURCE_20261111')]
from environment import PandaPushTRandom,default_metadata
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv

OUT=ROOT/'results/act_circle500_20261207'
CONFIG=dict(radius_m=.10,target_xy=[0.,0.],target_yaw_rad=0.,clearance_m=.01,iou_threshold=.85,
            stable_steps=10,max_policy_steps=2000,expert_max_steps=2400,train_episodes=500,val_episodes=50,
            recovery_rollouts=75,recovery_episodes=200,test_episodes=50,epochs=100,validation_every_steps=100,
            cameras=['birdview','agentview'],size=224,encoding='sincos_joint6')

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)
def read(path):return json.loads(Path(path).read_text())

class CirclePushT(PandaPushTRandom):
    def __init__(self,*args,**kwargs):
        self.circle_theta=0.;self.circle_phi=0.;self.radius=CONFIG['radius_m']
        super().__init__(*args,**kwargs)
    def _reset_internal(self):
        ManipulationEnv._reset_internal(self)
        if self.deterministic_reset:return
        self.target_xy=np.array(CONFIG['target_xy']);self.target_yaw=CONFIG['target_yaw_rad']
        xy=self.target_xy+self.radius*np.array([np.cos(self.circle_theta),np.sin(self.circle_theta)])
        yaw=self.target_yaw+self.circle_phi
        self.sim.data.set_joint_qpos(self.cube.joints[0],np.r_[xy,.815,np.cos(yaw/2),0.,0.,np.sin(yaw/2)])
        self.sim.data.set_joint_qvel(self.cube.joints[0],np.zeros(6))
        self.sim.model.body_pos[self.target_body_id]=np.r_[self.target_xy,.8005]
        self.sim.model.body_quat[self.target_body_id]=[np.cos(self.target_yaw/2),0,0,np.sin(self.target_yaw/2)]
    def _setup_references(self):
        super()._setup_references()
        gripper=self.robots[0].gripper['right']
        names=list(dict.fromkeys(list(gripper.contact_geoms)+list(gripper.visual_geoms)))
        self.clearance_gripper_ids=[self.sim.model.geom_name2id(n) for n in names]
        self.clearance_tee_ids=[self.sim.model.geom_name2id(n) for n in self.cube.contact_geoms]
        self._height_vertices={}
        import mujoco
        for gid in self.clearance_gripper_ids+self.clearance_tee_ids:
            if int(self.sim.model.geom_type[gid])==int(mujoco.mjtGeom.mjGEOM_MESH):
                mid=self.sim.model.geom_dataid[gid];adr=self.sim.model.mesh_vertadr[mid];n=self.sim.model.mesh_vertnum[mid]
                vertices=np.asarray(self.sim.model.mesh_vert[adr:adr+n],float).copy()
                try:
                    from scipy.spatial import ConvexHull
                    vertices=vertices[ConvexHull(vertices).vertices]
                except Exception:pass
                self._height_vertices[gid]=vertices
    def geometry_z(self,gid):
        import mujoco
        center=float(self.sim.data.geom_xpos[gid,2]);row=self.sim.data.geom_xmat[gid].reshape(3,3)[2]
        kind=int(self.sim.model.geom_type[gid]);size=self.sim.model.geom_size[gid]
        if gid in self._height_vertices:
            z=self._height_vertices[gid]@row;return center+float(z.min()),center+float(z.max())
        if kind==int(mujoco.mjtGeom.mjGEOM_BOX):extent=float(np.abs(row)@size)
        elif kind==int(mujoco.mjtGeom.mjGEOM_SPHERE):extent=float(size[0])
        elif kind==int(mujoco.mjtGeom.mjGEOM_CAPSULE):extent=float(abs(row[2])*size[1]+size[0])
        elif kind==int(mujoco.mjtGeom.mjGEOM_CYLINDER):extent=float(abs(row[2])*size[1]+size[0]*np.sqrt(max(0.,1-row[2]**2)))
        elif kind==int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):extent=float(np.linalg.norm(row*size))
        else:raise ValueError(f'Unimplemented height geometry {kind}')
        return center-extent,center+extent
    def circle_metrics(self):
        metrics=self.task_metrics()
        minimum=min(self.geometry_z(g)[0] for g in self.clearance_gripper_ids)
        maximum=max(self.geometry_z(g)[1] for g in self.clearance_tee_ids)
        metrics.update(gripper_lowest_z=minimum,tee_highest_z=maximum,gripper_clearance_m=minimum-maximum)
        metrics['qualified']=bool(metrics['upright'] and metrics['on_table'] and metrics['iou']>.85 and minimum-maximum>=CONFIG['clearance_m'])
        return metrics

def make_env(render=False,max_steps=3000):
    kwargs=dict(default_metadata()['env_kwargs']);kwargs.update(clutter_count=0,horizon=max_steps,ignore_done=True,
        has_renderer=False,has_offscreen_renderer=render,use_camera_obs=False,hard_reset=False)
    env=CirclePushT(**kwargs);env.expert_step_limit=max_steps
    return env

def reset_scene(env,job):
    from dataset import reseed
    env.circle_theta=float(job['theta']);env.circle_phi=float(job['phi']);reseed(env,int(job['seed']))
    obs=env.reset();env.sim.forward();env._update_observables(force=True)
    obs=env._get_observations(force_update=True)
    xy=env.sim.data.body_xpos[env.cube_body_id,:2]
    np.testing.assert_allclose(np.linalg.norm(xy-env.target_xy),.10,rtol=0,atol=1e-8)
    np.testing.assert_allclose(env.sim.data.body_xpos[env.target_body_id,:2],CONFIG['target_xy'],rtol=0,atol=1e-10)
    assert not env.clutter
    return obs

def latin_jobs(n,start,seed,kind):
    rng=np.random.default_rng(seed)
    theta=-np.pi+2*np.pi*(np.arange(n)+rng.uniform(.15,.85,n))/n
    phi=-np.pi+2*np.pi*(rng.permutation(n)+rng.uniform(.15,.85,n))/n
    return [dict(seed=start+i,episode_id=start+i,theta=float(theta[i]),phi=float(phi[i]),kind=kind) for i in range(n)]

def plan():
    path=OUT/'plan.json'
    if path.exists():return read(path)
    train=[dict(seed=81000000+i*20+j,episode_id=81000000+i*20+j,
        theta=float(-np.pi+2*np.pi*(i+.5)/25),phi=float(-np.pi+2*np.pi*(j+.5)/20),kind='original') for i in range(25) for j in range(20)]
    val=latin_jobs(50,81100000,2026120701,'validation')
    recover=latin_jobs(75,81200000,2026120702,'recovery_rollout')
    test=latin_jobs(50,81300000,2026120703,'test')
    result=dict(config=CONFIG,train=train,val=val,recovery_rollouts=recover,test=test,
                angular_sampling='Training: exact 25 theta x 20 phi midpoint grid. Other groups: independent Latin hypercubes; angles in [-pi, pi).')
    poses=[(round(j['theta'],10),round(j['phi'],10)) for j in train+val+recover+test]
    assert len(poses)==len(set(poses));atomic(path,result);return result
