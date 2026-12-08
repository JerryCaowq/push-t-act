"""Continue ACT with step-based validation and matched train/validation inference probes."""
import argparse, csv, json, random, shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from act.data import split_data, normalization, Chunks, normalize
from act.model import ACT, objective, masked_l1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',nargs='+',required=True); p.add_argument('--split-file',required=True); p.add_argument('--output',required=True)
    p.add_argument('--train-count',type=int); p.add_argument('--val-count',type=int,default=10)
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--samples-per-episode',type=int,default=16)
    p.add_argument('--chunk',type=int,default=50); p.add_argument('--hidden',type=int,default=256); p.add_argument('--latent',type=int,default=32); p.add_argument('--layers',type=int,default=3)
    p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--kl-weight',type=float,default=10.); p.add_argument('--workers',type=int,default=2); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--pretrained',action='store_true',help='Use ImageNet ResNet18 weights (may download)')
    p.add_argument('--paired-joint6-init', action='store_true', help='Match the 9D pilot initialization and insert a trainable zero-initialized cosine column')
    p.add_argument('--warm-start', type=str, help='Initialize from a policy checkpoint and keep its normalization')
    p.add_argument('--frame-cache', help='Use losslessly cached RGB frames on CUDA; zero DataLoader workers')
    p.add_argument('--clutter-count',type=int,help='Record the scene clutter count in the policy checkpoint')
    p.add_argument('--predict-iou',action='store_true',help='Append current-observation IoU as output channel 8')
    p.add_argument('--iou-weight',type=float,default=1.,help='Weight of current-IoU MSE alongside action L1 and KL')
    p.add_argument('--frame-cache-device',choices=['cuda','cpu'],default='cuda',
                   help='Store all cached RGB on CUDA, or stream identical frames from CPU memory maps')
    p.add_argument('--save-training-state',action='store_true',help='Save optimizer and random states after every epoch')
    p.add_argument('--resume',help='Resume a training_state.pt checkpoint')
    p.add_argument('--validation-every-steps',type=int,default=100,help='Validate every N optimizer updates; zero means epoch boundaries only')
    p.add_argument('--train-probe-file',help='JSON list of training episode IDs used for fixed prior-z=0 diagnostics')
    a=p.parse_args()
    if min(a.epochs,a.batch_size,a.samples_per_episode,a.chunk,a.hidden,a.latent,a.layers)<1 or a.hidden%8 or a.workers<0: p.error('Invalid training dimensions')
    if a.validation_every_steps<0:
        p.error('validation-every-steps must be nonnegative')
    if not np.isfinite(a.iou_weight) or a.iou_weight < 0:
        p.error('IoU weight must be finite and nonnegative')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    tr,val,cfg=split_data(a.data,a.split_file,a.val_count,a.seed); all_seeds=[r['seed'] for r in tr+val]
    if a.train_count is not None:
        if not 1<=a.train_count<=len(tr): p.error(f'Only {len(tr)} training episodes available after validation split')
        tr=tr[:a.train_count]
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if ((out/'history.csv').exists() or (out/'best.pt').exists()) and not a.resume:
        p.error('Choose a new output directory or provide --resume')
    if a.resume and a.warm_start:
        p.error('Resume and warm start are mutually exclusive')
    restart=torch.load(a.resume,map_location='cpu',weights_only=True) if a.resume else None
    if a.clutter_count is not None and a.clutter_count < 0:
        p.error('clutter count must be nonnegative')
    if restart and a.clutter_count != restart['args'].get('clutter_count'):
        p.error('Resume changes environment clutter count')
    parent = torch.load(a.warm_start,map_location='cpu',weights_only=True) if a.warm_start else None
    stats=restart['stats'] if restart else parent['stats'] if parent else normalization(tr); config=dict(qdim=cfg['qdim'],cameras=len(cfg['cameras']),chunk=a.chunk,hidden=a.hidden,latent=a.latent,layers=a.layers)
    if a.predict_iou:
        config['predict_iou'] = True
    initial_config = config.copy()
    if a.paired_joint6_init:
        if cfg.get('proprio_encoding') != 'sincos_joint6' or cfg['qdim'] != 10:
            p.error('Paired joint6 initialization requires a 10D sin/cos dataset')
        initial_config['qdim'] = 9
    model = ACT(**initial_config, pretrained=a.pretrained)
    if a.paired_joint6_init:
        projection = model.q_proj
        weights = projection.weight.detach()
        projection.weight = torch.nn.Parameter(torch.cat(
            (weights[:, :6], torch.zeros_like(weights[:, :1]), weights[:, 6:]), dim=1))
        projection.in_features = cfg['qdim']
    if parent:
        if cfg != parent['data_config'] or config != parent['model_config']:
            p.error('Warm-start model or input encoding mismatch')
        model.load_state_dict(parent['model'])
    if restart:
        if cfg!=restart['data_config'] or config!=restart['model_config']:
            p.error('Resume model or input encoding mismatch')
        if [r['seed'] for r in tr]!=restart['train_seeds'] or [r['seed'] for r in val]!=restart['val_seeds']:
            p.error('Resume dataset split differs from saved training state')
        for key in ('batch_size','samples_per_episode','chunk','hidden','latent','layers','lr','kl_weight','seed','predict_iou','iou_weight','pretrained'):
            if getattr(a,key)!=restart['args'][key]:
                p.error(f'Resume changes training parameter {key}')
        if restart['epoch']>a.epochs:
            p.error('Requested epochs precede the saved training epoch')
        model.load_state_dict(restart['model'])
    model = model.to(a.device)
    opt=torch.optim.AdamW([{'params':model.cnn.parameters(),'lr':a.lr*.1 if a.pretrained else a.lr}, {'params':[v for k,v in model.named_parameters() if not k.startswith('cnn.')]}],lr=a.lr,weight_decay=1e-4)
    if restart:
        opt.load_state_dict(restart['optimizer'])
    def loader(rows,training):
        return DataLoader(Chunks(rows,stats,a.chunk,a.samples_per_episode,training,with_iou=a.predict_iou),batch_size=a.batch_size,shuffle=training,num_workers=a.workers,pin_memory=a.device.startswith('cuda'),persistent_workers=a.workers>0)
    if a.frame_cache:
        from act.frame_cache import build_cache, CachedBatches
        if a.device!='cuda' or a.workers!=0:
            p.error('Frame cache requires --device cuda --workers 0')
        build_cache(tr+val,a.frame_cache)
        def cached(rows, indices, training):
            return CachedBatches(rows,stats,a.frame_cache,indices,a.chunk,a.samples_per_episode,a.batch_size,training,with_iou=a.predict_iou,image_device=a.frame_cache_device)
        tl=cached(tr,range(len(tr)),True)
        vl=cached(val,range(len(tr),len(tr)+len(val)),False)
        reference=Chunks(val,stats,a.chunk,a.samples_per_episode,False,with_iou=a.predict_iou)
        batch=next(iter(vl))
        for i in range(min(len(batch[0]),a.samples_per_episode)):
            for actual,expected in zip(batch,reference[i]):
                torch.testing.assert_close(actual[i].cpu(),expected,rtol=0,atol=0)
    else:
        tl,vl=loader(tr,True),loader(val,False)
    probe_rows=[]
    probe_ids=json.loads(Path(a.train_probe_file).read_text()) if a.train_probe_file else []
    if probe_ids:
        by_id={r['seed']:(i,r) for i,r in enumerate(tr)}
        if len(probe_ids)!=len(set(probe_ids)) or not set(probe_ids)<=set(by_id):
            p.error('Training probes must be unique training IDs, with no validation IDs')
        probe_rows=[by_id[i][1] for i in probe_ids]
        pl=cached(probe_rows,[by_id[i][0] for i in probe_ids],False) if a.frame_cache else loader(probe_rows,False)
    else:pl=None
    best=float('inf')
    base=dict(model_config=config,data_config=cfg,stats=stats,train_seeds=[r['seed'] for r in tr],val_seeds=[r['seed'] for r in val],reserved_seeds=all_seeds,args=vars(a))
    if a.clutter_count is not None:
        base['environment_config'] = dict(clutter_count=a.clutter_count)
    if parent:
        base['reserved_seeds'] = sorted(set(all_seeds) | set(parent['reserved_seeds']))
    base['train_probe_seeds']=probe_ids
    import h5py
    median_samples=[]
    train_ids=set(base['train_seeds'])
    for row in tr + val:
        with h5py.File(row['path']) as episode:
            meta = json.loads(episode.attrs['metadata_json'])
            if row['seed'] in train_ids:
                ts=((np.arange(a.samples_per_episode)+.5)*row['steps']/a.samples_per_episode).astype(int)
                median_samples.append(normalize(episode['action'][:][ts],stats,'action'))
        if 'source_scene_seed' in meta:
            base['reserved_seeds'].append(int(meta['source_scene_seed']))
    base['reserved_seeds'] = sorted(set(base['reserved_seeds']))
    median=np.median(np.concatenate(median_samples),axis=0).astype(np.float32)
    median_tensor=torch.tensor(median,device=a.device).view(1,1,7)
    base['constant_action_baseline']=dict(normalized_median=median.tolist(),method='Median of fixed, uniformly spaced training-only action samples; equal samples per episode')
    (out/'config.json').write_text(json.dumps(base,indent=2)); print(f'Train {len(tr)} / validation {len(val)} episodes, device={a.device}',flush=True)
    fields = ['epoch','loss','l1','kl','val_prior_l1']
    if a.predict_iou:
        fields += ['iou_mse','val_iou_mae','val_iou_rmse','selection_score']
    history=restart['history'] if restart else []
    start_epoch=restart['epoch']+1 if restart else 1
    validation_metrics=restart['validation_metrics'] if restart else {}
    if restart:
        best=restart['best_score']
        random.setstate(restart['python_rng_state'])
        numpy_state=restart['numpy_rng_state']
        np.random.set_state((numpy_state[0],np.asarray(numpy_state[1],dtype=np.uint32),*numpy_state[2:]))
        torch.set_rng_state(restart['torch_rng_state'])
        if a.device.startswith('cuda'):
            torch.cuda.set_rng_state_all(restart['cuda_rng_states'])

    batches_per_epoch=(len(tr)*a.samples_per_episode+a.batch_size-1)//a.batch_size
    global_step=int(restart.get('global_step',restart['epoch']*batches_per_epoch)) if restart else 0
    initial_step=global_step
    if restart and not (out/'best.pt').exists():
        inherited=Path(a.resume).with_name('best.pt')
        if not inherited.exists():p.error('Resume into a new directory requires the source best.pt alongside training_state.pt')
        shutil.copy2(inherited,out/'best.pt')
    # An interruption may leave a valid best checkpoint newer than the last epoch optimizer snapshot.
    if (out/'best.pt').exists():
        incumbent=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
        best=min(best,float(incumbent.get('selection_score',incumbent['val_prior_l1'])))
        del incumbent
    step_fields=['global_step','epoch','kind','posterior_train_l1_epoch','train_prior_l1','val_prior_l1',
        'train_val_gap','train_constant_median_l1','val_constant_median_l1','train_iou_mae','val_iou_mae',
        'train_iou_rmse','val_iou_rmse','selection_score','train_action_mae_by_dim','val_action_mae_by_dim']
    step_history=[]
    step_path=out/'step_validation.csv'
    if step_path.exists():
        with step_path.open() as stream:
            step_history=[r for r in csv.DictReader(stream) if int(r['global_step'])<=global_step]
    last_validation_step=None
    history_file=(out/'history.csv').open('w',newline='')
    step_file=step_path.open('w',newline='')
    epoch_writer=csv.DictWriter(history_file,fieldnames=fields)
    step_writer=csv.DictWriter(step_file,fieldnames=step_fields)
    epoch_writer.writeheader();epoch_writer.writerows(history);history_file.flush()
    step_writer.writeheader();step_writer.writerows(step_history);step_file.flush()

    def evaluate_batches(batches):
        error=baseline_error=0.;actions_count=0;iou_abs=iou_sq=iou_count=0
        by_dim=np.zeros(7,np.float64)
        with torch.no_grad():
            for batch in batches:
                q,im,y,pad=[x.to(a.device,non_blocking=True) for x in batch[:4]]
                pred=model(q,im)[0]
                mask=pad[:,:,None]
                difference=(pred[...,:7]-y).abs().masked_fill(mask,0)
                error+=float(difference.sum().item())
                by_dim+=difference.sum((0,1)).cpu().numpy()
                baseline_error+=float((median_tensor-y).abs().masked_fill(mask,0).sum().item())
                actions_count+=int((~pad).sum().item())
                if a.predict_iou:
                    e=pred[:,0,7]-batch[4].to(a.device,non_blocking=True)
                    iou_abs+=float(e.abs().sum().item());iou_sq+=float(e.square().sum().item());iou_count+=len(q)
        if not actions_count:raise RuntimeError('No nonpadding validation actions')
        return dict(l1=error/(7*actions_count),baseline_l1=baseline_error/(7*actions_count),
            action_mae_by_dim=(by_dim/actions_count).tolist(),
            iou_mae=iou_abs/iou_count if iou_count else 0.,iou_rmse=float(np.sqrt(iou_sq/iou_count)) if iou_count else 0.)

    def validate(epoch,kind,posterior_l1):
        nonlocal best,validation_metrics,last_validation_step
        # Increasing validation frequency must not alter training randomness or BatchNorm statistics.
        python_state=random.getstate();numpy_state=np.random.get_state();cpu_state=torch.get_rng_state()
        cuda_state=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else []
        was_training=model.training
        try:
            model.eval()
            vm=evaluate_batches(vl)
            tm=evaluate_batches(pl) if pl is not None else None
        finally:
            model.train(was_training)
            random.setstate(python_state);np.random.set_state(numpy_state);torch.set_rng_state(cpu_state)
            if a.device.startswith('cuda'):torch.cuda.set_rng_state_all(cuda_state)
        score=vm['l1']+(a.iou_weight*vm['iou_rmse']**2 if a.predict_iou else 0.)
        validation_metrics=dict(val_prior_l1=vm['l1'])
        if a.predict_iou:
            validation_metrics.update(val_iou_mae=vm['iou_mae'],val_iou_rmse=vm['iou_rmse'],selection_score=score)
        if not all(np.isfinite(v) for v in validation_metrics.values()):raise RuntimeError('Nonfinite validation metric')
        row=dict(global_step=global_step,epoch=epoch,kind=kind,posterior_train_l1_epoch=posterior_l1,
            train_prior_l1=tm['l1'] if tm else '',val_prior_l1=vm['l1'],train_val_gap=vm['l1']-tm['l1'] if tm else '',
            train_constant_median_l1=tm['baseline_l1'] if tm else '',val_constant_median_l1=vm['baseline_l1'],
            train_iou_mae=tm['iou_mae'] if tm else '',val_iou_mae=vm['iou_mae'],
            train_iou_rmse=tm['iou_rmse'] if tm else '',val_iou_rmse=vm['iou_rmse'],selection_score=score,
            train_action_mae_by_dim=json.dumps(tm['action_mae_by_dim']) if tm else '',
            val_action_mae_by_dim=json.dumps(vm['action_mae_by_dim']))
        step_history.append(row);step_writer.writerow(row);step_file.flush();last_validation_step=global_step
        print('VALIDATION '+json.dumps(row),flush=True)
        if score<best:
            best=score
            temporary=out/'best.tmp'
            torch.save(dict(base,model=model.state_dict(),epoch=epoch,global_step=global_step,**validation_metrics),temporary)
            temporary.replace(out/'best.pt')
        return row

    try:
        baseline=validate(start_epoch-1,'resume_baseline' if restart else 'initial_baseline','')
        # The first continuation validation uses the identical, untouched holdout and prior z=0 protocol.
        if restart:
            expected=float(restart['validation_metrics']['val_prior_l1'])
            difference=abs(float(baseline['val_prior_l1'])-expected)
            (out/'resume_validation_check.json').write_text(json.dumps(dict(expected=expected,
                actual=baseline['val_prior_l1'],absolute_difference=difference,global_step=global_step),indent=2))
            if difference>1e-4:raise RuntimeError('Continuation baseline does not reproduce the checkpoint validation metric')
        for ep in range(start_epoch,a.epochs+1):
            model.train();sums=np.zeros(4);n=0
            for batch in tl:
                q,im,y,pad=[x.to(a.device,non_blocking=True) for x in batch[:4]]
                opt.zero_grad(set_to_none=True)
                pred,mu,lv=model(q,im,y,pad)
                loss,l1,kl=objective(pred[...,:7],y,pad,mu,lv,a.kl_weight)
                iou_mse=loss.new_zeros(())
                if a.predict_iou:
                    iou_mse=torch.nn.functional.mse_loss(pred[:,0,7],batch[4].to(a.device,non_blocking=True))
                    loss=loss+a.iou_weight*iou_mse
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                b=len(q);sums+=b*np.array([loss.item(),l1.item(),kl.item(),iou_mse.item()]);n+=b;global_step+=1
                if a.validation_every_steps and global_step%a.validation_every_steps==0:
                    validate(ep,'interval',float(sums[1]/n))
            if last_validation_step!=global_step:validate(ep,'epoch_end',float(sums[1]/n))
            row=dict(epoch=ep,loss=sums[0]/n,l1=sums[1]/n,kl=sums[2]/n,val_prior_l1=validation_metrics['val_prior_l1'])
            if a.predict_iou:row.update(iou_mse=sums[3]/n,**{k:validation_metrics[k] for k in ['val_iou_mae','val_iou_rmse','selection_score']})
            row={k:int(v) if k=='epoch' else float(v) for k,v in row.items()}
            history.append(row);epoch_writer.writerow(row);history_file.flush();print('EPOCH '+json.dumps(dict(row,global_step=global_step)),flush=True)
            if a.save_training_state or a.resume:
                numpy_state=np.random.get_state()
                state=dict(base,model=model.state_dict(),optimizer=opt.state_dict(),epoch=ep,global_step=global_step,best_score=best,
                    validation_metrics=validation_metrics,history=history,step_history=step_history,python_rng_state=random.getstate(),
                    numpy_rng_state=(numpy_state[0],numpy_state[1].tolist(),*numpy_state[2:]),torch_rng_state=torch.get_rng_state(),
                    cuda_rng_states=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else [])
                temporary=out/'training_state.tmp';torch.save(state,temporary);temporary.replace(out/'training_state.pt')
        torch.save(dict(base,model=model.state_dict(),epoch=a.epochs,global_step=global_step,**validation_metrics),out/'last.pt')
        (out/'step_schedule_summary.json').write_text(json.dumps(dict(initial_step=initial_step,final_step=global_step,
            validation_every_steps=a.validation_every_steps,interval_validations=sum(r['kind']=='interval' for r in step_history),
            train_probe_episodes=len(probe_rows),validation_observations=len(val)*a.samples_per_episode,
            rng_preserved_during_validation=True,extra_epoch_end_validations=True),indent=2))
    finally:
        history_file.close();step_file.close()

if __name__=='__main__':main()
