"""Circle-policy rollouts, exact test criterion and expert handoff mining."""
from protected150_common import *
import argparse,hashlib,time
from collections import deque
import torch
from act.model import ACT
from act.data import normalize
from vision_data import proprio,rgb
from forward_expert import pose,signature,valid
from dataset import Video
from types import SimpleNamespace


def load_policy(path):
    ck=torch.load(path,map_location='cpu',weights_only=True);model=ACT(**ck['model_config']).cuda().eval();model.load_state_dict(ck['model'],strict=True)
    return ck,model

def rollout(job,checkpoint,folder,mine=False,video=False,loaded=None,development=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);result=folder/'result.json'
    if result.exists():return read(result)
    ck,model=loaded or load_policy(checkpoint);cfg=ck['data_config'];stats=ck['stats']
    p=protocol()
    allowed=p['development'] if development else p['fresh_test']
    assert any(job==j for j in allowed), 'Scene must match the pre-registered evaluation suite'
    if not development:
        assert int(job['seed']) not in ck['reserved_seeds']
        assert (DEST/'selection.json').exists(), 'Fresh evaluation must follow checkpoint selection'
        assert sha(DEST/'selection.json')==(DEST/'selection.sha256').read_text().strip(), 'Selection lock changed'

    env=make_env(True,2200);writer=None
    try:
        started=time.time();obs=reset_scene(env,job);m=env.circle_metrics();trace=[];actions=[];predictions=[];candidates=[];streak=0
        if video:
            writer=Video(folder/'replay.mp4',env,SimpleNamespace(camera='agentview',width=640,height=480,max_steps=2000))
        def track(t):
            xy,yaw,_,_=pose(env)
            trace.append(dict(step=t,iou=m['iou'],x=float(xy[0]),y=float(xy[1]),yaw=float(yaw),eef=np.asarray(obs['robot0_eef_pos']).tolist(),
                gripper_lowest_z=m['gripper_lowest_z'],tee_highest_z=m['tee_highest_z'],clearance_m=m['gripper_clearance_m'],qualified=m['qualified']))
            if writer:writer.append(str(job['seed']),t,m,'ACT','policy',m['qualified'])
        track(0);stop='step_cap';last_candidate=-200
        for start in range(0,2000,10):
            q=normalize(proprio(obs,cfg['proprio_encoding']),stats,'qpos')
            images=np.stack([rgb(env,c,cfg['size']) for c in cfg['cameras']]).transpose(0,3,1,2).copy()
            with torch.inference_mode():pred=model(torch.from_numpy(q)[None].cuda(),torch.from_numpy(images)[None].cuda())[0][0].cpu().numpy()
            assert np.isfinite(pred).all()
            if pred.shape[-1]>7:predictions.append(dict(step=len(actions),true_iou=m['iou'],predicted_iou=float(pred[0,7])))
            chunk=np.clip(pred[:10,:7]*np.asarray(stats['action_std'])+np.asarray(stats['action_mean']),-1,1).astype(np.float32)
            for action in chunk:
                obs,*_=env.step(action.astype(float));actions.append(action);m=env.circle_metrics();track(len(actions))
                streak=streak+1 if m['qualified'] else 0
                if streak>=10:stop='success';break
                if not valid(m):stop='invalid_pose';break
            if stop in ['success','invalid_pose']:break
            t=len(actions)
            if mine and t>=100 and t-last_candidate>=140 and len(candidates)<4 and m['iou']<.85:
                recent=trace[-61:];long=trace[-121:]
                xy=np.array([[r['x'],r['y']] for r in recent]);eef=np.array([r['eef'] for r in recent]);yaw=np.unwrap([r['yaw'] for r in recent])
                span=float(np.linalg.norm(np.ptp(xy,axis=0)));eef_span=float(np.linalg.norm(np.ptp(eef,axis=0)));yaw_span=float(np.ptp(yaw))
                low_progress=span<.002 and yaw_span<np.deg2rad(2) and max(r['iou'] for r in recent)-min(r['iou'] for r in recent)<.01
                robot_stall=eef_span<.008
                long_no_progress=len(long)>=121 and max(r['iou'] for r in long)-min(r['iou'] for r in long)<.01
                if low_progress and (robot_stall or long_no_progress):
                    index=len(candidates);path=folder/f'handoff_{index}.npz'
                    np.savez_compressed(path,actions=np.asarray(actions,np.float32),signature=signature(env,obs))
                    candidate=dict(index=index,source_seed=job['seed'],prefix_path=str(path),step=t,theta=job['theta'],phi=job['phi'],
                        iou=m['iou'],object_span_m=span,yaw_span_rad=yaw_span,eef_span_m=eef_span,
                        reason='object_and_robot_stall' if robot_stall else 'prolonged_no_progress')
                    candidates.append(candidate);last_candidate=t
        np.savez_compressed(folder/'rollout.npz',actions=np.asarray(actions,np.float32),
            iou=[r['iou'] for r in trace],object_xy=[[r['x'],r['y']] for r in trace],yaw=[r['yaw'] for r in trace],
            eef=[r['eef'] for r in trace],clearance_m=[r['clearance_m'] for r in trace])
        atomic(folder/'trace.json',dict(trace=trace,predictions=predictions))
        r=dict(job=job,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),evaluation_suite='development' if development else 'fresh',success=stop=='success',stop_reason=stop,steps=len(actions),final_iou=m['iou'],
            peak_iou=max(r['iou'] for r in trace),final_clearance_m=m['gripper_clearance_m'],stable_qualified_steps=streak,
            candidates=candidates,wall_seconds=time.time()-started,video=str(folder/'replay.mp4') if video else None,
            success_definition='True IoU > .85 and actual lowest gripper geometry >= actual highest T geometry + .01m, for 10 consecutive controls')
        atomic(result,r);print('ROLLOUT',job['seed'],r['success'],r['final_iou'],len(candidates),flush=True);return r
    finally:
        if writer:writer.close()
        env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',choices=['development','fresh'],required=True);p.add_argument('--index',type=int,required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--folder',required=True);a=p.parse_args()
    job=protocol()['development' if a.suite=='development' else 'fresh_test'][a.index]
    rollout(job,a.checkpoint,a.folder,video=a.suite=='fresh',development=a.suite=='development')
