"""Expert-only labels, physical replay and synchronized visual circle demonstrations."""
from circle_task import *
import argparse,hashlib,time,traceback
import h5py
from circle_expert_ready import solve
from forward_expert import signature,valid
from vision_data import VisionRecorder
from act.data import inspect

def collect(job,folder,candidates=8,prefix_path=None,max_steps=2400):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/'result.json'
    if result_path.exists() and read(result_path).get('accepted'):return read(result_path)
    prefix=[];handoff_signature=None
    if prefix_path:
        with np.load(prefix_path) as p:
            prefix=p['actions'];handoff_signature=p['signature']
    env=make_env(False,5000)
    def reset():
        obs=reset_scene(env,job)
        for a in prefix:obs,*_=env.step(np.asarray(a,np.float32).astype(float))
        if handoff_signature is not None:np.testing.assert_allclose(signature(env,obs),handoff_signature,atol=2e-5,rtol=0)
        return obs
    try:
        actions,tags,details=solve(env,reset,max_steps=max_steps,candidates=candidates)
        final_signature=signature(env,env._get_observations(force_update=True))
    except Exception as err:
        result=dict(accepted=False,job=job,error=str(err),traceback=traceback.format_exc(),candidates=candidates)
        atomic(result_path,result);return result
    finally:env.close()
    np.savez_compressed(folder/'expert_actions.npz',actions=actions,tags=np.asarray(tags),prefix=np.asarray(prefix))
    env=make_env(True,5000);rec=VisionRecorder(folder/'demo.hdf5',encoding='sincos_joint6')
    heights=[];qualified=[];positions=[];tilts=[]
    try:
        obs=reset_scene(env,job)
        for a in prefix:obs,*_=env.step(np.asarray(a,np.float32).astype(float))
        initial_signature=signature(env,obs)
        if handoff_signature is not None:np.testing.assert_allclose(initial_signature,handoff_signature,atol=2e-5,rtol=0)
        def observe():
            m=env.circle_metrics();rec.observe(obs,env,m,bool(m['upright'] and m['on_table'] and m['iou']>.85))
            heights.append([m['gripper_lowest_z'],m['tee_highest_z'],m['gripper_clearance_m']]);qualified.append(m['qualified'])
            positions.append(env.sim.data.body_xpos[env.cube_body_id].copy());tilts.append(float(env.sim.data.body_xmat[env.cube_body_id].reshape(3,3)[2,2]))
            return m
        m=observe();initial=dict(m)
        for a,tag in zip(actions,tags):
            obs,*_=env.step(a.astype(float));rec.action(a,*tag);m=observe()
            if not valid(m):raise ValueError('recorded_replay_invalid')
        np.testing.assert_allclose(signature(env,obs),final_signature,atol=2e-5,rtol=0)
        stable=0
        for q in reversed(qualified[1:]):
            if not q:break
            stable+=1
        if stable<20:raise ValueError(f'geometric_success_not_stable:{stable}')
        calibration={'circle_task.py':hashlib.sha256((ROOT/'circle_task.py').read_bytes()).hexdigest()}
        meta=dict(seed=job['episode_id'],source_scene_seed=job['seed'],initial_yaw_deg=float(-np.rad2deg(job['phi'])),
            scene_reset_yaw_deg=float(-np.rad2deg(job['phi'])),theta_rad=job['theta'],phi_rad=job['phi'],
            radius_m=.10,target_xy=[0.,0.],target_yaw_rad=0.,stable_steps=stable,steps=len(actions),
            control_hz=20,action_dim=7,clutter_count=0,split='train_candidate',intended_split='val' if job['kind']=='validation' else 'train',
            data_category=job['kind'],controller='circle_open_physics_lookahead_state_ready',calibration_sha256=calibration,
            expert_code_sha256=hashlib.sha256((ROOT/'circle_expert_ready.py').read_bytes()).hexdigest(),success_threshold=.85,required_gripper_clearance_m=.01,final_iou=m['iou'],final_clearance_m=m['gripper_clearance_m'],
            source_prefix=str(prefix_path) if prefix_path else None,expert_only_action_labels=True,expert_max_steps=max_steps,planning_candidates=candidates,**{'expert_details':details})
        rec.file.create_dataset('task/gripper_lowest_z',data=np.asarray(heights,np.float32)[:,0])
        rec.file.create_dataset('task/tee_highest_z',data=np.asarray(heights,np.float32)[:,1])
        rec.file.create_dataset('task/gripper_clearance_m',data=np.asarray(heights,np.float32)[:,2])
        rec.file.create_dataset('task/qualified',data=qualified)
        rec.file.create_dataset('task/object_xyz',data=positions)
        rec.file.create_dataset('task/upright_cosine',data=tilts)
        rec.save(folder/'demo.npz',meta)
        row=inspect(folder/'demo.hdf5')
        u=np.asarray(actions);contact=np.array([tag[1] in ['push','trim'] for tag in tags]);opens=(u[:,-1]<0)
        result=dict(accepted=True,job=job,path=row['path'],steps=len(actions),initial_iou=initial['iou'],final_iou=m['iou'],
            final_clearance_m=m['gripper_clearance_m'],qualified_stable_steps=stable,open_action_fraction=float(opens.mean()),
            contact_steps=int(contact.sum()),open_contact_steps=int(np.sum(contact&opens)),
            open_contact_fraction=float(opens[contact].mean()) if contact.any() else 0.,
            expert_max_steps=max_steps,planning_candidates=candidates,maximum_replay_signature_error=float(np.max(np.abs(signature(env,obs)-final_signature))),expert_details=details)
        atomic(result_path,result);return result
    except Exception as err:
        result=dict(accepted=False,job=job,error=str(err),traceback=traceback.format_exc(),candidates=candidates)
        atomic(result_path,result);return result
    finally:rec.close();env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['train','val'],required=True);p.add_argument('--index',type=int,required=True)
    p.add_argument('--candidates',type=int,default=8);a=p.parse_args();job=plan()[a.kind][a.index]
    import fcntl
    folder=OUT/'collection'/a.kind/str(job['episode_id']);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=folder/'result.json'
        if previous.exists() and not read(previous).get('accepted'):a.candidates=max(12,a.candidates)
        result=collect(job,folder,a.candidates)
    print(json.dumps(result),flush=True)
    if not result['accepted']:raise SystemExit(1)
if __name__=='__main__':main()
