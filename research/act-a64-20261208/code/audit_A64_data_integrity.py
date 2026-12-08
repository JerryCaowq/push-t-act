"""Read-only audit of A64 lineage, sampled data, normalization, and heldout evaluation."""
from protected150_common import *
import h5py,torch
from act.data import inspect,normalization
from train_protected150 import Sampler
from vision_data import sincos_joint6
OUT_AUDIT=DEST/'release_audit'

def maximum_run(values):
 best=n=0
 for x in values:n=n+1 if x else 0;best=max(best,n)
 return best

def main():
 OUT_AUDIT.mkdir(exist_ok=True);p=protocol();path=DEST/'checkpoint_A/step_2000.pt';actual_sha=sha(path)
 ck=torch.load(path,map_location='cpu',weights_only=True);parent=torch.load(PARENT,map_location='cpu',weights_only=True);stateA=torch.load(DEST/'checkpoint_A/training_state.pt',map_location='cpu',weights_only=True)
 assert actual_sha=='7ad83f614285270e7ae9d0785b65b1d6a60f3d3ab6f7c4aab18897e0fd4b7a3e'
 assert ck['parent_sha256']==sha(PARENT)==p['parent_sha256'];assert ck['parent_optimizer_step']==parent['global_step']==34400 and ck['fine_tune_step']==2000
 assert all(torch.equal(v,stateA['model'][k]) for k,v in ck['model'].items())
 batchnorm_steps=[dict(layer=k,parent=int(parent['model'][k]),final=int(v),difference=int(v-parent['model'][k])) for k,v in ck['model'].items() if k.endswith('num_batches_tracked')]
 assert batchnorm_steps and all(r['difference']==2000 and r['parent']==34400 for r in batchnorm_steps)
 optimizer_steps=sorted({int(x['step']) for x in stateA['optimizer']['state'].values() if 'step' in x});assert optimizer_steps==[2000]
 split=read(BASE/'split.json');splitA=read(DEST/'split_A.json');splitB=read(DEST/'split_B.json')
 assert ck['train_seeds']==parent['train_seeds']==split['train']==splitA['train']==splitB['train'][:700]
 assert ck['val_seeds']==parent['val_seeds']==split['val']==splitA['val']
 train_ids=set(ck['train_seeds']);val_ids=set(ck['val_seeds']);test_ids={j['seed'] for j in p['fresh_test']};assert len(train_ids)==700 and len(val_ids)==50 and len(test_ids)==50
 assert not train_ids&val_ids and not test_ids&(train_ids|val_ids|set(ck['reserved_seeds']))
 assert ck['stats']==parent['stats']
 tr=[inspect(BASE/'data'/f'{eid}.hdf5') for eid in ck['train_seeds']];va=[inspect(BASE/'data'/f'{eid}.hdf5') for eid in ck['val_seeds']]
 fingerprints={};cross_split_duplicate=[];within_train_duplicate=[];sources={'train':set(),'val':set()};physical_initial=[];proprio_checks=0
 cache=Path((DEST/'frame_cache.txt').read_text().strip());spec=read(cache/'episodes.json');assert [r['seed'] for r in spec[:700]]==ck['train_seeds'] and len(spec)==850
 image_cache_checks=0
 for i,(kind,row) in enumerate([('train',x) for x in tr]+[('val',x) for x in va]):
  path=Path(row['path']);eid=row['seed']
  with h5py.File(path) as h:
   meta=json.loads(h.attrs['metadata_json']);sources[kind].add(meta['source_scene_seed']);assert meta['expert_only_action_labels']
   q=h['observations/qpos'][:];actions=h['action'][:];target=h['task/target_xy_yaw'][:];xyz=h['task/object_xyz'][:]
   digest=hashlib.sha256()
   for array in [q,actions,target,xyz]:digest.update(np.ascontiguousarray(array).tobytes())
   fp=digest.hexdigest()
   if fp in fingerprints:
    previous=fingerprints[fp]
    if previous['kind']!=kind:cross_split_duplicate.append([previous['eid'],eid])
    elif kind=='train':within_train_duplicate.append([previous['eid'],eid])
   else:fingerprints[fp]=dict(kind=kind,eid=eid)
   if kind=='train':
    frames=np.load(cache/f'{i}.npy',mmap_mode='r');assert frames.shape==(row['steps'],2,224,224,3)
    middle=row['steps']//2
    for j,camera in enumerate(row['cameras']):np.testing.assert_array_equal(frames[middle,j],h['observations/images/'+camera][middle]);image_cache_checks+=1
    del frames
  with np.load(path.with_suffix('.npz')) as z:
   joints=np.arctan2(z['obs/robot0_joint_pos_sin'],z['obs/robot0_joint_pos_cos']).astype(np.float32);grip=z['obs/robot0_gripper_qpos'].astype(np.float32)
   expected=sincos_joint6(np.concatenate([joints,grip],axis=1));np.testing.assert_array_equal(q,expected);proprio_checks+=1
   quat=z['obs/cube_quat'][0];yaw=float(np.arctan2(2*(quat[3]*quat[2]+quat[0]*quat[1]),1-2*(quat[1]**2+quat[2]**2)))
   physical_initial.append(dict(kind=kind,eid=eid,xy=xyz[0,:2].tolist(),yaw=yaw))
  if (i+1)%100==0:print('AUDITED_EPISODES',i+1,'/750',flush=True)
 assert not cross_split_duplicate and not (sources['train']&sources['val']) and not test_ids&(sources['train']|sources['val'])
 expected_stats=normalization(tr);normalization_error={key:float(np.max(np.abs(np.asarray(expected_stats[key])-np.asarray(ck['stats'][key])))) for key in expected_stats};assert max(normalization_error.values())<1e-10
 all_rows=tr+[inspect(DEST/'data_B'/f'{eid}.hdf5') for eid in splitB['train'][700:]]
 assert [r['seed'] for r in all_rows]==splitB['train']
 sampler=Sampler(all_rows,{},'A',42);episode_counts=np.zeros(700,np.int64);start=np.r_[0,np.cumsum([r['steps'] for r in all_rows[:-1]])];seen=set();maximum_index=-1;maximum_global_index=-1
 sample_hash=hashlib.sha256()
 for update in range(2000):
  ep,t=sampler.draw(update);assert np.all(ep<700)
  length=np.array([all_rows[i]['steps'] for i in ep]);assert np.all((t>=0)&(t<length))
  last=start[ep]+t+np.minimum(49,length-t-1);assert np.all(last<start[ep]+length) and np.all(last<start[700])
  maximum_index=max(maximum_index,int(ep.max()));maximum_global_index=max(maximum_global_index,int(last.max()));np.add.at(episode_counts,ep,1);seen.update(int(i) for i in ep)
  sample_hash.update(np.stack([ep,t],axis=1).astype('<i8').tobytes())
 assert sampler.rng.bit_generator.state==stateA['sampler_state'] and sampler.counts==stateA['sampling_counts'];assert len(seen)==700
 selection=read(DEST/'selection.json');assert sha(DEST/'selection.json')==(DEST/'selection.sha256').read_text().strip()
 lock_time=(DEST/'selection.json').stat().st_mtime;test_start=[];evaluation=[];fresh=DEST/'fresh'/('A_2000_'+actual_sha[:10]);summary=read(fresh/'summary.json')
 assert {r['job']['seed'] for r in summary['cases']}==test_ids
 initial_match=[]
 for result in summary['cases']:
  seed=result['job']['seed'];assert result['checkpoint_sha256']==actual_sha and result['evaluation_suite']=='fresh'
  assert result['job']==next(j for j in p['fresh_test'] if j['seed']==seed)
  folder=fresh/str(seed);trace=read(folder/'trace.json')['trace'];max_run=maximum_run([r['qualified'] for r in trace]);assert result['success']==(max_run>=10)
  assert len(trace)==result['steps']+1
  with np.load(folder/'rollout.npz') as z:assert len(z['actions'])==result['steps'] and z['actions'].shape[1]==7
  xy=np.array([trace[0]['x'],trace[0]['y']]);yaw=trace[0]['yaw']
  for prior in physical_initial:
   angle=abs(np.arctan2(np.sin(yaw-prior['yaw']),np.cos(yaw-prior['yaw'])))
   if np.linalg.norm(xy-prior['xy'])<1e-8 and angle<1e-7:initial_match.append([seed,prior['eid']])
  st=(folder/'result.json').stat().st_mtime-result['wall_seconds'];test_start.append(st)
  evaluation.append(dict(seed=seed,success=result['success'],final_iou=result['final_iou'],max_qualified_streak=max_run))
 all_fresh_start=[]
 for f in (DEST/'fresh').glob('*/*/result.json'):
  r=read(f);all_fresh_start.append(f.stat().st_mtime-r['wall_seconds'])
 assert not initial_match and min(all_fresh_start)>lock_time
 # Model and test-plan timestamps use the unchanged source checkpoint paths.
 model_time=(DEST/'checkpoint_A/step_2000.pt').stat().st_mtime;plan_time=(DEST/'fresh_test_plan.json').stat().st_mtime
 assert plan_time<model_time<lock_time<min(all_fresh_start)
 assert sum(r['success'] for r in evaluation)==32 and len(evaluation)==50
 source_changes={name:dict(expected=value,actual=sha(ROOT/name)) for name,value in read(DEST/'implementation_sha256.json').items() if sha(ROOT/name)!=value};assert not source_changes
 audit=dict(audit='Read-only A64 data and evaluation integrity audit',training=dict(train_episodes=700,val_episodes=50,original=500,recovery=200,base_run_optimizer_updates=35000,
   inherited_checkpoint_optimizer_updates=34400,additional_optimizer_updates=2000,lineage_updates_on_released_weights=36400,parent_sha256=sha(PARENT),weights_sha256=actual_sha,
   batchnorm_update_counts=batchnorm_steps,optimizer_step_values=optimizer_steps,checkpoint_matches_saved_training_state=True),
   split=dict(train_val_episode_overlap=[],train_val_source_scene_overlap=[],fresh_train_val_or_source_seed_overlap=[],cross_split_duplicate_episode_payloads=cross_split_duplicate,
    exact_fresh_initial_pose_matches=initial_match,within_train_duplicate_payloads=within_train_duplicate),
   normalization=dict(train_only_recomputed=True,maximum_absolute_error_by_statistic=normalization_error,unchanged_during_A_finetune=True),
   actual_A_sampling=dict(replayed_optimizer_updates=2000,sampled_states=int(episode_counts.sum()),unique_sampled_episodes=len(seen),maximum_episode_index=maximum_index,
    new150_samples=0,validation_samples_in_gradient_batches=0,fresh_test_samples_in_gradient_batches=0,saved_sampler_rng_reproduced_exactly=True,
    sample_sequence_sha256=sample_hash.hexdigest(),episode_count_min=int(episode_counts.min()),episode_count_max=int(episode_counts.max()),no_cross_episode_action_chunks=True),
   observations=dict(proprioception_recomputed_from_only_robot_joint_and_gripper_observations=proprio_checks,cached_camera_frames_verified=image_cache_checks,
    policy_inputs='Unannotated RGB from birdview/agentview and10D robot proprioception; no object pose, true IoU, expert actions or future images at inference.',
    true_iou_use='Supervision target during training and external success judgment during evaluation; not policy input. Video text overlays are not passed to the CNN.'),
   timing=dict(fresh_plan_locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(plan_time)),A_checkpoint_saved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(model_time)),
    candidate_selection_locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(lock_time)),earliest_fresh_rollout_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(min(all_fresh_start))),
    selection_hash_valid=True,candidates_locked_before_all_fresh_evaluations=True),
   evaluation=dict(planned=50,evaluated=50,successes=32,success_rate=.64,mean_final_iou=float(np.mean([r['final_iou'] for r in evaluation])),all_weights_matched=True,all_success_flags_recomputed=True,cases=evaluation),
   conclusion='No evidence of train/validation/test data leakage or test-driven parameter updates was found in the checked data, saved sampler state, normalization, model lineage and evaluation records.',
   qualification='The user chose A for publication after comparing the fresh50 results of parent/A/B. Its64% is the observed result on this locked50-scene comparison set; later selecting the winner is model-selection bias, not training-data leakage, and is not an additional independent replication.',
   scope='Assertions establish consistency of recorded artifacts and source code; they are not a mathematical guarantee against every possible unrecorded event.')
 atomic(OUT_AUDIT/'data_integrity_audit.json',audit);print(json.dumps({k:v for k,v in audit.items() if k not in ['training','evaluation']},indent=2),flush=True)
if __name__=='__main__':main()
