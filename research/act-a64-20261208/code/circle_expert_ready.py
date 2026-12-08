"""Contact expert with measured simulation lookahead and open-gripper pushes."""
from circle_task import *
import copy,time
from dataclasses import replace
from types import SimpleNamespace
import mujoco
from forward_expert import Runner,pose,valid,signature,push,LocalMemory,wrapped
from geometry import FACE_BY_NAME,PRIORS
from joint_lookahead import augmented,Proposal,loss,Lattice

class ReadyRunner(Runner):
    def __init__(self,env,reset,stable=10,max_steps=2400,grip=-1.):
        super().__init__(env,reset,stable,max_steps);self.grip=grip
    def step(self,a,tag):
        a=np.asarray(a,np.float32).astype(float);a[-1]=self.grip
        return super().step(a,tag)
    def move(self,desired,wrist=None,cap=.55,grip=None):
        return super().move(desired,wrist,cap,self.grip)
    def reached(self):return self.streak>=10 and self.env.circle_metrics()['qualified']
    def preparation_state(self, target_xy=None):
        # Each finger must reach its physical joint target. The close target
        # is zero, while the open target is the farther joint-range endpoint.
        robot=self.env.robots[0];gripper=robot.gripper['right']
        limits=np.asarray([self.env.sim.model.jnt_range[self.env.sim.model.joint_name2id(j)] for j in gripper.joints])
        targets=limits[np.arange(len(limits)),np.argmax(np.abs(limits),axis=1)] if self.grip<0 else np.zeros(len(limits))
        q=np.asarray(self.obs['robot0_gripper_qpos'])
        eef=np.asarray(self.obs['robot0_eef_pos'])
        finger_error=float(np.max(np.abs(q-targets)))
        xy_error=0. if target_xy is None else float(np.linalg.norm(eef[:2]-target_xy))
        return dict(ready=bool(eef[2]>=.932 and xy_error<=.003 and finger_error<=.0015),
                    eef_z_m=float(eef[2]),xy_error_m=xy_error,finger_error_m=finger_error)
    def prepare(self,closed=False):
        # Idempotent: an already lifted robot with the requested aperture takes
        # no actions, including the repeated call before the next contact.
        target_xy=np.asarray(self.obs['robot0_eef_pos'])[:2].copy()
        target=np.r_[target_xy,.935]
        for _ in range(60):
            if not valid(self.m):return False
            if self.preparation_state(target_xy)['ready']:return True
            phase='lift' if self.obs['robot0_eef_pos'][2]<.932 else ('open' if self.grip<0 else 'close')
            if not self.step(self.move(target),('expert',phase)):return False
        return valid(self.m) and self.preparation_state(target_xy)['ready']
    def release(self):
        for _ in range(55):
            if not valid(self.m) or self.m['iou']<=.85:return False
            if self.reached():return True
            eef=np.asarray(self.obs['robot0_eef_pos'])
            if not self.step(self.move(np.r_[eef[:2],.925]),('expert','release_clearance')):return False
        return self.reached()

class Snapshot:
    def __init__(self,env):
        self.kind=mujoco.mjtState.mjSTATE_INTEGRATION
        self.state=np.empty(mujoco.mj_stateSize(env.sim.model._model,self.kind))
        mujoco.mj_getState(env.sim.model._model,env.sim.data._data,self.state,self.kind)
        self.grip=env.robots[0].gripper['right'].current_action.copy()
        self.timestep=env.timestep;self.cur_time=env.cur_time
        self.goal_pos=env.sim.model.body_pos[env.target_body_id].copy();self.goal_quat=env.sim.model.body_quat[env.target_body_id].copy()
        self.target_xy=env.target_xy.copy();self.target_yaw=env.target_yaw
    def restore(self,env):
        env.sim.model.body_pos[env.target_body_id]=self.goal_pos;env.sim.model.body_quat[env.target_body_id]=self.goal_quat
        env.target_xy=self.target_xy.copy();env.target_yaw=self.target_yaw
        mujoco.mj_setState(env.sim.model._model,env.sim.data._data,self.state,self.kind)
        env.robots[0].gripper['right'].current_action=self.grip.copy()
        env.timestep=self.timestep;env.cur_time=self.cur_time;env.done=False
        env.sim.forward()
        for controller in env.robots[0].part_controllers.values():
            if hasattr(controller,'reset_goal'):controller.reset_goal()
        env._update_observables(force=True)
        return env._get_observations(force_update=True)

def solve(env,reset,trial=None,max_steps=2400,candidates=8):
    own=trial is None
    if own:trial=make_env(False,max_steps+100)
    r=ReadyRunner(env,reset,max_steps=max_steps);r.start()
    r.grip=1. if float(env.robots[0].gripper['right'].current_action[0])>0 else -1.
    priors,faces=augmented(PRIORS,FACE_BY_NAME);memory=LocalMemory(priors,faces)
    records=[];started=time.time();stagnant=0
    try:
        for contact in range(24):
            if r.m['iou']>.85 and r.release():break
            if not valid(r.m) or len(r.actions)>max_steps-100:break
            if not r.prepare():break
            q=pose(env)[3]
            raw_options=Lattice(memory.rates,faces).plan(q,r.obs['robot0_eef_pos'],max_steps-len(r.actions),env.target_xy,env.target_yaw,limit=40,closed=True)
            options=sorted((p for p in raw_options if not memory.blocked(q,p)),key=lambda p:memory.rank(q,p))
            if not options:break
            # Distinct faces first; closed-tip fallback also uses real physics rather than closed calibration.
            selected=[];seen=set()
            for p in options:
                if p.face not in seen:selected.append(p);seen.add(p.face)
            for p in options:
                if p not in selected:selected.append(p)
            selected=selected[:candidates]
            if abs(q[2])<np.deg2rad(18):
                delta=env.target_xy-pose(env)[0]
                normal=np.array([np.cos(pose(env)[1]),np.sin(pose(env)[1])])
                distance=float(delta@normal)
                if distance>.004:
                    selected.insert(0,Proposal('xp_center',min(distance,.09),0.,'trim' if distance<.025 else 'push'))
            snapshot=Snapshot(env);best=None
            for p in selected:
                for grip in [-1.,1.]:
                    obs=snapshot.restore(trial)
                    rr=ReadyRunner(trial,lambda:obs,max_steps=min(260,max_steps-len(r.actions)),grip=grip)
                    rr.start();rr.streak=r.streak
                    try:
                        if grip!=r.grip and not rr.prepare():continue
                        clear=push(rr,p,faces)
                    except (ValueError,np.linalg.LinAlgError):continue
                    if not valid(rr.m) or not rr.actions:continue
                    actual_pose=pose(trial)[3]
                    if not rr.reached() and np.linalg.norm(actual_pose[:2]-q[:2])<.0005 and abs(wrapped(actual_pose[2]-q[2]))<np.deg2rad(.2):continue
                    score=float(loss(pose(trial)[3]))-.025*rr.m['iou']+.000018*len(rr.actions)
                    if grip>0:score+=.0025  # Open pushes preferred unless measured improvement justifies narrow contact.
                    if rr.reached():score-=1.
                    if best is None or score<best[0]:best=(score,p,grip,rr.actions,rr.tags,clear,signature(trial,rr.obs),dict(rr.m))
            if best is None:break
            _,p,grip,actions,tags,clear,expected,trial_metrics=best
            before=pose(env)[3];old_value=float(loss(before))-.025*r.m['iou'];r.grip=grip
            # Lookahead contains a precomputed action sequence. Re-check
            # preparation on the executing robot, rather than blindly replaying
            # a stale number of preparation controls from the trial simulator.
            executed_start=len(r.actions);index=0
            while index<len(actions):
                a,tag=actions[index],tags[index]
                if tag[1] in {'lift','open','close'}:
                    while index<len(actions) and tags[index][1] in {'lift','open','close'}:index+=1
                    if not r.prepare():break
                else:
                    if not r.step(a,tag):break
                    index+=1
            actual_steps=len(r.actions)-executed_start
            difference=float(np.max(np.abs(signature(env,r.obs)-expected)))
            if not valid(r.m):raise ValueError('executed_contact_invalid_pose')
            after=pose(env)[3];memory.record(before,after,p,clear,actual_steps)
            value=float(loss(after))-.025*r.m['iou']
            stagnant=stagnant+1 if value>=old_value-.0003 else 0
            records.append(dict(contact=contact,face=p.face,grip='open' if grip<0 else 'closed',steps=actual_steps,planned_steps=len(actions),iou=r.m['iou'],pose=after.tolist(),replay_error=difference))
            print('CONTACT',len(records),p.face,'open' if grip<0 else 'closed','IoU',round(r.m['iou'],4),'steps',len(r.actions),flush=True)
            if r.reached() or stagnant>=5:break
        if r.m['iou']>.85:r.release()
        if not r.reached():
            # Closed-tip compatibility expert is a measured recovery fallback;
            # it does not replace already successful open contact trajectories.
            assert isinstance(env,PandaPushTRandom)
            env.contact_calibration_environment='random'
            from task_manager import run as legacy_expert
            from contact_planner import load_model
            args=SimpleNamespace(rotation_model=str(ROOT/'config/contact_model.json'),response_model=str(ROOT/'config/contact_response_model.json'),max_steps=max_steps)
            for restart in [False,True]:
                remaining=max_steps if restart else max_steps-len(r.actions)
                if remaining<300:continue
                if not restart:
                    if not valid(r.m) or not r.prepare():continue
                    current=lambda:env._get_observations(force_update=True)
                else:current=reset
                rr=ReadyRunner(env,current,max_steps=remaining,grip=1.)
                try:
                    initial=current();angle=-float(np.rad2deg(pose(env)[3][2]))
                    node,_,_,reason=legacy_expert(rr,args,angle,load_model(args.response_model))
                    print('FALLBACK',restart,reason,round(rr.m['iou'],4),len(rr.actions),flush=True)
                except (ValueError,np.linalg.LinAlgError) as error:
                    print('FALLBACK_ERROR',restart,str(error),flush=True);continue
                if not rr.reached():continue
                if restart:r=rr
                else:
                    r.actions+=rr.actions;r.tags+=rr.tags;r.obs=rr.obs;r.m=rr.m;r.streak=rr.streak;r.grip=rr.grip
                records.append(dict(fallback='closed_compatibility_expert',restart_from_source=restart,steps=len(rr.actions),reason=reason,iou=r.m['iou']))
                break
        if not r.reached():raise ValueError(f"expert_failed:iou={r.m['iou']:.4f},steps={len(r.actions)},contacts={len(records)}")
        # Teach a short, stationary, collision-free successful finish.
        target=np.r_[r.obs['robot0_eef_pos'][:2],max(.925,float(r.obs['robot0_eef_pos'][2]))]
        for _ in range(20):
            r.step(r.move(target),('terminal','clear_hold'))
            if not env.circle_metrics()['qualified']:raise ValueError('terminal_success_lost')
        return np.asarray(r.actions,np.float32),r.tags,dict(contacts=records,wall_seconds=time.time()-started,metrics=env.circle_metrics())
    finally:
        if own:trial.close()
