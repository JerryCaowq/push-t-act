"""Rebuild the original 500+200 demonstrations with state-ready preparation, then train ACT."""
from circle_task import *
import argparse,csv,fcntl,hashlib,math,os,shutil,subprocess,tempfile,time,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
import h5py
DEST=ROOT/'results/act_ready700_20261208'
PILOT=OUT/'expert_ready_comparison_20261208'
WORKERS=16
SOURCES=['circle_task.py','circle_expert_ready.py','circle_collect_ready.py','src/forward_expert.py','src/vision_data.py',
         'src/dataset.py','circle_rollout.py','train_act_steps.py','act/model.py','act/data.py','act/frame_cache.py','run_ready700_experiment.py']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def status(stage,**kw):atomic(DEST/'pipeline_status.json',dict(stage=stage,time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),unix_time=time.time(),pid=os.getpid(),**kw))
def check_sources():
    saved=read(DEST/'protocol.json')['source_sha256']
    for name,value in saved.items():
        if digest(ROOT/name)!=value:raise RuntimeError('Source changed during experiment: '+name)

def build_protocol():
    path=DEST/'protocol.json'
    if path.exists():check_sources();return read(path)
    previous=read(OUT/'split_v2.json');old_recovery=read(OUT/'recovery_manifest.json')['accepted']
    by_id={r['job']['episode_id']:r for r in old_recovery}
    jobs=[]
    for kind,key in [('original','train'),('validation','val')]:
        for j in plan()[key]:
            jobs.append(dict(job=j,category=kind,prefix=None,baseline=str(OUT/'collection'/key/str(j['episode_id'])/'demo.hdf5')))
    for eid in previous['train'][500:]:
        r=by_id[eid];jobs.append(dict(job=r['job'],category='recovery',prefix=r['handoff']['prefix_path'],
            baseline=r['path'],handoff=r['handoff'],rollout_index=r['rollout_index'],state_group=r['state_group']))
    assert len(jobs)==750 and len({r['job']['episode_id'] for r in jobs})==750
    test_seeds={j['seed'] for j in plan()['test']};assert not test_seeds&{r['job']['seed'] for r in jobs}
    pilot=read(PILOT/'protocol.json');reused={}
    for c in pilot['cases']:
        source=PILOT/'collection'/f"case_{c['case']:02d}"/'new'
        r=read(source/'result.json');assert r['accepted']
        assert digest(ROOT/'circle_expert_ready.py')==read(PILOT/'code_hashes.json')['circle_expert_ready.py']
        reused[str(c['source_episode_id'])]=str(source)
    p=dict(jobs=jobs,train=previous['train'],val=previous['val'],training_episodes=700,validation_episodes=50,
        train_category_counts={'original':500,'recovery':200},reused_pilot=reused,
        expert='circle_expert_ready.solve',expert_ready='EEF z >= .932m, XY error <= .003m, each finger position error <= .0015m. Actual execution re-checks preparation; repeated preparation returns immediately.',
        retry_schedule=[{'candidates':8,'max_steps':2400},{'candidates':12,'max_steps':2400},{'candidates':16,'max_steps':3200}],
        collection_workers=WORKERS,epochs=100,validation_every_steps=100,seed=42,batch_size=32,samples_per_episode=16,
        model='ACT; two RGB cameras; joint6 sin/cos; chunk50; IoU auxiliary output; hidden256 latent32 layers3; scratch initialization',
        closed_loop_test='Paired original 50 test scenes; no test states in training; best checkpoint selected using validation only.',
        success='True IoU > .85 and actual gripper clearance >= .01m; expert final20 controls, policy10 consecutive controls.',
        baseline_model_sha256=read(OUT/'training_result_v2.json')['model_sha256'],
        source_sha256={name:digest(ROOT/name) for name in SOURCES},
        namespaces={name:os.readlink('/proc/self/ns/'+name) for name in ['mnt','user','pid','net']})
    atomic(path,p)
    for name in SOURCES:
        dst=DEST/'source'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
    return p

def folder_for(item):return DEST/'collection'/item['category']/str(item['job']['episode_id'])

def import_pilot(item,source):
    folder=folder_for(item);folder.mkdir(parents=True,exist_ok=True)
    result=folder/'result.json'
    if result.exists() and read(result).get('accepted'):return read(result)
    source=Path(source);r=read(source/'result.json');old_id=r['job']['episode_id'];eid=item['job']['episode_id']
    for name in ['demo.hdf5','demo.npz','expert_actions.npz']:shutil.copy2(source/name,folder/name)
    with h5py.File(folder/'demo.hdf5','r+') as h:
        meta=json.loads(h.attrs['metadata_json']);assert meta['expert_code_sha256']==digest(ROOT/'circle_expert_ready.py')
        meta['seed']=eid;meta['data_category']=item['category'];meta['intended_split']='val' if item['category']=='validation' else 'train'
        meta['imported_pilot_episode_id']=old_id;meta['imported_pilot_path']=str(source)
        meta['episode_identifier_migration']='Only episode ID and provenance changed; actions, observations, RGB and task labels unchanged.'
        h.attrs['metadata_json']=json.dumps(meta)
    with np.load(folder/'demo.npz') as z:values={k:z[k] for k in z.files}
    values['metadata_json']=np.array(json.dumps(meta));np.savez_compressed(folder/'demo.npz',**values)
    r.update(job=item['job'],path=str((folder/'demo.hdf5').resolve()),imported_pilot_episode_id=old_id,imported_pilot_path=str(source))
    atomic(result,r);return r

def worker(index,budget,max_steps):
    check_sources();item=read(DEST/'protocol.json')['jobs'][index]
    folder=folder_for(item)/f'attempt_c{budget}_s{max_steps}';folder.mkdir(parents=True,exist_ok=True)
    from circle_collect_ready import collect
    r=collect(item['job'],folder,budget,item['prefix'],max_steps=max_steps)
    check_sources();print(json.dumps(r),flush=True)
    return r.get('accepted',False)

def collect_one(pair):
    index,item=pair;folder=folder_for(item);folder.mkdir(parents=True,exist_ok=True);final=folder/'result.json'
    if final.exists() and read(final).get('accepted'):return read(final)
    attempts=[]
    for schedule in read(DEST/'protocol.json')['retry_schedule']:
        budget,limit=schedule['candidates'],schedule['max_steps'];attempt=folder/f'attempt_c{budget}_s{limit}';attempt.mkdir(exist_ok=True)
        result=attempt/'result.json'
        if not(result.exists() and read(result).get('accepted')):
            with (attempt/'collection.log').open('a') as stream:
                try:
                    cp=subprocess.run([sys.executable,'-u',str(ROOT/'run_ready700_experiment.py'),'--worker',str(index),
                        '--candidates',str(budget),'--max-steps',str(limit)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
                except subprocess.TimeoutExpired:atomic(result,dict(accepted=False,error='collection_timeout_1800s',job=item['job']))
        row=read(result) if result.exists() else dict(accepted=False,error='worker_no_result',job=item['job'])
        attempts.append(dict(candidates=budget,max_steps=limit,accepted=row.get('accepted',False),error=row.get('error')))
        if row.get('accepted'):
            row.update(category=item['category'],attempts=attempts,baseline=item['baseline'],source_prefix=item['prefix'])
            if item['category']=='recovery':
                row.update(handoff=item['handoff'],rollout_index=item['rollout_index'],state_group=item['state_group'])
            atomic(final,row);return row
    row=dict(accepted=False,job=item['job'],category=item['category'],attempts=attempts,error='all_expert_attempts_failed')
    atomic(final,row);return row

def collect_all(p):
    for item in p['jobs']:
        source=p['reused_pilot'].get(str(item['job']['episode_id']))
        if source:import_pilot(item,source)
    completed=[];failed=[];started=time.time()
    status('collecting_expert',target_train=700,target_validation=50,workers=WORKERS,reused_pilot=8)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures=[pool.submit(collect_one,x) for x in enumerate(p['jobs'])]
        for future in as_completed(futures):
            r=future.result();(completed if r.get('accepted') else failed).append(r)
            counts={kind:sum(x['job']['kind']==kind for x in completed) for kind in ['original','recovery','validation']}
            n=len(completed)+len(failed);elapsed=time.time()-started
            progress=dict(accepted=len(completed),failed=len(failed),finished=n,total=750,counts=counts,workers=WORKERS,
                elapsed_seconds=elapsed,eta_seconds=elapsed*(750-n)/max(1,n),recent_episode=r['job']['episode_id'],recent_success=r.get('accepted',False))
            atomic(DEST/'collection_progress.json',progress);status('collecting_expert',**progress)
            if n%10==0 or n==750:atomic(DEST/'collection_manifest.json',dict(accepted=completed,failed=failed))
            print('COLLECTION',n,'/750',len(completed),'accepted',len(failed),'failed',flush=True)
    atomic(DEST/'collection_manifest.json',dict(accepted=completed,failed=failed))
    if failed:raise RuntimeError(f'{len(failed)} exact-state expert jobs failed; training gated until resolved (see collection_manifest.json)')
    assert len(completed)==750
    return completed

def readiness(o,grip,target_xy):
    q=np.asarray(o['robot0_gripper_qpos']);target=np.array([.04,-.04]) if grip<0 else np.zeros(2)
    return bool(o['robot0_eef_pos'][2]>=.932 and np.max(np.abs(q-target))<=.0015 and np.linalg.norm(o['robot0_eef_pos'][:2]-target_xy)<=.003)

def audit_data(p,rows):
    from act.data import inspect,split_data
    check_sources();status('auditing_data',episodes=len(rows));by={r['job']['episode_id']:r for r in rows}
    data=DEST/'data';data.mkdir(exist_ok=True);audit=[];problems=[];prep_names={'lift','open','close'}
    for item in p['jobs']:
        eid=item['job']['episode_id'];r=by[eid];path=Path(r['path']);row=inspect(path)
        with h5py.File(path) as h:
            meta=json.loads(h.attrs['metadata_json']);assert meta['seed']==eid
            assert meta['expert_code_sha256']==p['source_sha256']['circle_expert_ready.py']
            assert meta['source_scene_seed']==item['job']['seed'] and meta['expert_only_action_labels']
            assert abs(meta['theta_rad']-item['job']['theta'])<1e-12 and abs(meta['phi_rad']-item['job']['phi'])<1e-12
            assert meta['clutter_count']==0 and meta['calibration_sha256']=={'circle_task.py':p['source_sha256']['circle_task.py']}
            assert np.max(np.abs(h['task/target_xy_yaw'][:]))<1e-9
            assert np.all(h['task/qualified'][-20:]) and np.all(h['task/iou'][-20:]>.85) and np.all(h['task/gripper_clearance_m'][-20:]>=.01)
            # Compare the actual starting physical observations with the original episode.
            with h5py.File(item['baseline']) as old:
                np.testing.assert_allclose(h['observations/qpos'][0],old['observations/qpos'][0],atol=2e-6,rtol=0)
                np.testing.assert_allclose(h['task/object_xyz'][0],old['task/object_xyz'][0],atol=2e-6,rtol=0)
        with np.load(path.with_suffix('.npz')) as z:
            phase=z['phase'];stage=z['stage'];u=z['actions'];prep=(stage=='expert')&np.isin(phase,list(prep_names));target=None;redundant=bad=exits=0
            for t in np.flatnonzero(prep):
                obs={k:z['obs/'+k][t] for k in ['robot0_eef_pos','robot0_gripper_qpos']}
                if t==0 or not prep[t-1] or u[t,-1]!=u[t-1,-1]:target=np.asarray(obs['robot0_eef_pos'])[:2].copy()
                redundant+=int(readiness(obs,u[t,-1],target))
                if t==len(u)-1 or not prep[t+1]:
                    obs={k:z['obs/'+k][t+1] for k in ['robot0_eef_pos','robot0_gripper_qpos']};exits+=1;bad+=int(not readiness(obs,u[t,-1],target))
        a=dict(episode_id=eid,category=item['category'],steps=row['steps'],prep_controls=int(prep.sum()),redundant_preparation_controls=redundant,
            unready_preparation_exits=bad,preparation_exits=exits,final_iou=r['final_iou'],clearance_m=r['final_clearance_m'],path=str(path.resolve()))
        if redundant or bad:problems.append(a)
        audit.append(a);dest=data/f'{eid}.hdf5'
        if not dest.exists():dest.symlink_to(path.resolve())
    report=dict(episodes=750,train=700,val=50,identical_original_initial_states=True,full_25x20_circle_grid=True,original_recovery_states_preserved=True,
        final_geometric_success_all=True,synchronous_T_plus_1=True,expert_only_labels=True,readiness_problems=problems,
        total_preparation_controls=sum(a['prep_controls'] for a in audit),redundant_preparation_controls=sum(a['redundant_preparation_controls'] for a in audit),
        unready_preparation_exits=sum(a['unready_preparation_exits'] for a in audit),episodes_audit=audit)
    atomic(DEST/'dataset_audit.json',report)
    if problems:raise RuntimeError(f'Readiness gate failed in {len(problems)} episodes; do not train until reviewed')
    cfg=read(OUT/'split_v2.json')['config'];split=dict(train=p['train'],val=p['val'],config=cfg)
    atomic(DEST/'split.json',split)
    shutil.copy2(OUT/'train_probe_v2.json',DEST/'train_probe.json')
    tr,va,cfg=split_data([data],DEST/'split.json',50,42);assert len(tr)==700 and len(va)==50
    atomic(DEST/'dataset_manifest.json',dict(train=700,val=50,source='All labels from the state-ready expert; no policy prefix actions used as labels.',
        distribution=p['train_category_counts'],data=str(data),split=str(DEST/'split.json'),episodes=audit))
    return tr,va

def train(p,tr,va):
    import torch
    check_sources();checkpoint=DEST/'checkpoint';done=checkpoint/'last.pt';result=DEST/'training_result.json'
    if result.exists() and done.exists():
        final=torch.load(done,map_location='cpu',weights_only=True)
        if final['epoch']==100 and final['global_step']==35000:return checkpoint/'best.pt'
    cachefile=DEST/'frame_cache.txt'
    if not cachefile.exists():cachefile.write_text(tempfile.mkdtemp(prefix='act_ready700_',dir='/tmp'))
    cache=cachefile.read_text().strip();frame_bytes=sum(r['steps']*len(r['cameras'])*r['size']**2*3 for r in tr+va)
    storage='cuda' if frame_bytes<180*1024**3 else 'cpu'
    args=['train_act_steps.py','--data',DEST/'data','--split-file',DEST/'split.json','--output',checkpoint,'--epochs','100','--val-count','50',
        '--batch-size','32','--samples-per-episode','16','--chunk','50','--hidden','256','--latent','32','--layers','3','--lr','0.0001',
        '--kl-weight','10','--iou-weight','1','--seed','42','--workers','0','--device','cuda','--predict-iou','--clutter-count','0',
        '--save-training-state','--frame-cache',cache,'--frame-cache-device',storage,'--validation-every-steps','100','--train-probe-file',DEST/'train_probe.json']
    if (checkpoint/'training_state.pt').exists():args+=['--resume',checkpoint/'training_state.pt']
    atomic(DEST/'training_plan.json',dict(arguments=list(map(str,args)),training_episodes=700,validation_episodes=50,initialized_from_scratch=True,
        baseline_configuration= str(OUT/'training_plan_v2.json'),raw_frame_bytes=frame_bytes,cache_storage=storage))
    status('training',epochs=100,expected_optimizer_updates=35000,validation_every_steps=100,device='cuda',cache_storage=storage)
    with (DEST/'train.log').open('a') as stream:subprocess.run([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    last=torch.load(done,map_location='cpu',weights_only=True);best=torch.load(checkpoint/'best.pt',map_location='cpu',weights_only=True)
    assert last['epoch']==100 and last['global_step']==35000
    assert best['train_seeds']==p['train'] and best['val_seeds']==p['val']
    with (checkpoint/'step_validation.csv').open() as f:validation=list(csv.DictReader(f))
    steps=[int(r['global_step']) for r in validation if r['kind']=='interval'];assert steps==list(range(100,35001,100))
    r=dict(final_epoch=100,final_optimizer_step=35000,interval_validations=len(steps),validation_schedule_exact=True,initialized_from_scratch=True,
        best_epoch=best['epoch'],best_step=best['global_step'],val_action_l1=best['val_prior_l1'],val_iou_mae=best['val_iou_mae'],
        model_sha256=digest(checkpoint/'best.pt'),checkpoint=str(checkpoint/'best.pt'))
    atomic(result,r);return checkpoint/'best.pt'

def evaluate(checkpoint):
    check_sources();status('evaluating',test_episodes=50,parallel_workers=4)
    def one(i):
        job=plan()['test'][i];folder=DEST/'test'/str(job['seed']);folder.mkdir(parents=True,exist_ok=True);result=folder/'result.json'
        if not result.exists():
            with (folder/'rollout.log').open('a') as stream:
                subprocess.run([sys.executable,'-u','circle_rollout.py','--kind','test','--index',str(i),'--checkpoint',str(checkpoint),'--folder',str(folder)],
                    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        return read(result)
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(one,i) for i in range(50)]):
            rows.append(future.result());atomic(DEST/'test_progress.json',dict(completed=len(rows),total=50,successes=sum(r['success'] for r in rows)))
    rows.sort(key=lambda r:r['job']['seed']);old=read(OUT/'report.json')['test_v2'];oldby={r['job']['seed']:r for r in old['cases']}
    assert set(oldby)=={r['job']['seed'] for r in rows}
    summary=dict(episodes=50,successes=sum(r['success'] for r in rows),success_rate=sum(r['success'] for r in rows)/50,
        mean_final_iou=float(np.mean([r['final_iou'] for r in rows])),mean_peak_iou=float(np.mean([r['peak_iou'] for r in rows])),cases=rows,
        old_policy_successes=old['successes'],old_mean_final_iou=old['mean_final_iou'],old_mean_peak_iou=old['mean_peak_iou'],
        both_success=sum(r['success'] and oldby[r['job']['seed']]['success'] for r in rows),
        new_only_success=sum(r['success'] and not oldby[r['job']['seed']]['success'] for r in rows),
        old_only_success=sum(not r['success'] and oldby[r['job']['seed']]['success'] for r in rows),
        checkpoint_selection='Fixed heldout validation; test results never select model',same_50_scenes=True,
        inference='CUDA',rendering='NVIDIA EGL',physics='MuJoCo CPU, same as original experiment')
    atomic(DEST/'evaluation.json',summary);return summary

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=build_protocol();rows=collect_all(p);tr,va=audit_data(p,rows);checkpoint=train(p,tr,va);tests=evaluate(checkpoint)
        assert digest(OUT/'checkpoint_v2/best.pt')==p['baseline_model_sha256']
        report=dict(protocol=str(DEST/'protocol.json'),dataset_audit=str(DEST/'dataset_audit.json'),training=read(DEST/'training_result.json'),evaluation=tests,
            baseline_preserved=True,expert_success_is_not_ACT_success=True)
        atomic(DEST/'report.json',report);status('complete',training_epochs=100,test_successes=tests['successes'],test_episodes=50)
        print('COMPLETE',tests['successes'],'/50',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int);parser.add_argument('--candidates',type=int,default=8);parser.add_argument('--max-steps',type=int,default=2400);a=parser.parse_args()
    if a.worker is not None:
        if not worker(a.worker,a.candidates,a.max_steps):raise SystemExit(1)
    else:
        try:main()
        except Exception:
            atomic(DEST/'pipeline_error.json',dict(time=time.time(),error=traceback.format_exc()));status('error',error=traceback.format_exc());raise
