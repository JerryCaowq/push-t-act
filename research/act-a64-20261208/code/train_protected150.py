"""Two matched 2000-update warm starts sharing immutable RGB data; exact stratified sampling."""
from protected150_common import *
import argparse,csv,random,tempfile,copy
import h5py,torch
from act.data import inspect,normalize,Chunks
from act.model import ACT,objective
from act.frame_cache import build_cache,CachedBatches

class Sampler:
 def __init__(self,rows,events,branch,seed=42):
  self.rows=rows;self.events=events;self.branch=branch;self.rng=np.random.default_rng(seed);self.counts={k:0 for k in ['background','repair','protection','event']}
  self.pools={'background':np.r_[np.arange(700),np.arange(808,850)],'repair':np.arange(700,754),'protection':np.arange(754,808)}
 def draw(self,step):
  if self.branch=='A':groups=[('background',self.rng.integers(0,700,32))]
  else:
   counts=[(20,6,6),(19,7,6),(19,6,7),(19,7,6),(19,6,7)][step%5]
   groups=[(name,self.rng.choice(self.pools[name],size=count)) for name,count in zip(['background','repair','protection'],counts)]
  episodes=[];times=[]
  for name,ids in groups:
   self.counts[name]+=len(ids)
   for i in ids:
    event=name!='background' and self.rng.random()<.5
    t=int(self.rng.choice(self.events[i])) if event else int(self.rng.integers(self.rows[i]['steps']))
    self.counts['event']+=int(event);episodes.append(int(i));times.append(t)
  order=self.rng.permutation(32);return np.array(episodes)[order],np.array(times)[order]

def event_indices(path):
 with np.load(Path(path).resolve().with_suffix('.npz')) as z:phase=z['phase'];stage=z['stage'];a=z['actions']
 n=len(a);change=np.flatnonzero(np.r_[True,phase[1:]!=phase[:-1]]);mask=np.arange(n)<20
 for t in change:mask[max(0,t-3):min(n,t+4)]=True
 with h5py.File(path) as f:mask|=(f['task/iou'][:-1]>.8)&(f['task/gripper_clearance_m'][:-1]<.01)&(a[:,2]>.05)
 mask&=stage!='terminal';result=np.flatnonzero(mask);assert len(result)>0
 return result

def batch_from(bank,episodes,times):
 lengths=bank.lengths[episodes];pos=torch.as_tensor(bank.starts[episodes]+times,device='cuda');remaining=torch.as_tensor(lengths-times,device='cuda')
 pad=bank.offsets[None,:]>=remaining[:,None];loc=pos[:,None]+torch.minimum(bank.offsets[None,:],remaining[:,None]-1)
 return bank.q[pos],bank.rgb[pos].permute(0,1,4,2,3).contiguous(),bank.actions[loc].masked_fill(pad[:,:,None],0),pad,bank.current_ious[pos]

def fixed_validation(rows,stats):
 data=Chunks(rows,stats,50,samples=16,training=False,with_iou=True);all_values=[data[i] for i in range(len(data))]
 return tuple(torch.stack([x[k] for x in all_values]).cuda() for k in range(5))

def validate(model,values):
 model.eval();squared=absolute=count=error=actions_count=0.
 with torch.inference_mode():
  for start in range(0,len(values[0]),32):
   q,im,y,pad,iou=[v[start:start+32] for v in values];pred=model(q,im)[0];valid=~pad
   error+=float((pred[...,:7]-y).abs().masked_fill(pad[:,:,None],0).sum());actions_count+=int(valid.sum())*7
   d=pred[:,0,7]-iou;absolute+=float(d.abs().sum());squared+=float(d.square().sum());count+=len(q)
 return dict(val_prior_l1=error/actions_count,val_iou_mae=absolute/count,val_iou_rmse=float(np.sqrt(squared/count)),selection_score=error/actions_count+squared/count)

def setup_data():
 split=read(DEST/'split_B.json');rows=[inspect(DEST/'data_B'/f'{eid}.hdf5') for eid in split['train']];val=[inspect(DEST/'data_B'/f'{eid}.hdf5') for eid in split['val']]
 cachefile=DEST/'frame_cache.txt'
 if not cachefile.exists():cachefile.write_text(tempfile.mkdtemp(prefix='act_protected150_',dir='/tmp'))
 cache=Path(cachefile.read_text().strip());cache.mkdir(exist_ok=True)
 oldcache=Path((BASE/'frame_cache.txt').read_text().strip());oldspec=read(oldcache/'episodes.json');by_id={r['seed']:i for i,r in enumerate(oldspec)}
 for i,row in enumerate(rows[:700]):
  old=oldspec[by_id[row['seed']]];assert old['path']==row['path'] and old['steps']==row['steps'];link=cache/f'{i}.npy'
  if not link.exists():link.symlink_to(oldcache/f"{by_id[row['seed']]}.npy")
 build_cache(rows,cache);return rows,val,cache

def run(branches=('A','B'),updates=2000):
 check_core();assert updates==2000
 parent=torch.load(PARENT,map_location='cpu',weights_only=True);assert sha(PARENT)==protocol()['parent_sha256']
 rows,val,cache=setup_data();assert len(rows)==850 and len(val)==50
 raw_bytes=sum(r['steps']*2*224*224*3 for r in rows)
 if raw_bytes>210*1024**3:raise RuntimeError('Training RGB bank exceeds reserved CUDA memory budget')
 state('loading_cuda_training_bank',train_episodes=850,raw_frame_bytes=raw_bytes)
 bank=CachedBatches(rows,parent['stats'],cache,range(850),50,16,32,True,with_iou=True,image_device='cuda')
 validation=fixed_validation(val,parent['stats']);events={i:event_indices(row['path']) for i,row in enumerate(rows) if i>=700 and i<808}
 initial=[]
 for branch in branches:
  out=DEST/f'checkpoint_{branch}';out.mkdir(exist_ok=True);result=out/'training_result.json'
  if result.exists() and read(result)['optimizer_updates']==updates:continue
  random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
  model=ACT(**parent['model_config']).cuda();model.load_state_dict(parent['model'],strict=True)
  assert all(torch.equal(value.cpu(),parent['model'][key]) for key,value in model.state_dict().items())
  initial.append(branch);sampler=Sampler(rows,events,branch);opt=torch.optim.AdamW([{'params':model.cnn.parameters()},{'params':[v for k,v in model.named_parameters() if not k.startswith('cnn.')]}],lr=1e-5,weight_decay=1e-4)
  ids=read(DEST/f'split_{branch}.json')['train'];reserved=set(parent['reserved_seeds'])|set(ids)|set(read(DEST/f'split_{branch}.json')['val'])
  for row in rows[:700] if branch=='A' else rows:
   with h5py.File(row['path']) as f:reserved.add(int(json.loads(f.attrs['metadata_json'])['source_scene_seed']))
  base=dict(model_config=parent['model_config'],data_config=parent['data_config'],stats=parent['stats'],train_seeds=ids,val_seeds=parent['val_seeds'],reserved_seeds=sorted(reserved),
   environment_config=parent['environment_config'],args=dict(device='cuda',seed=42,lr=1e-5,kl_weight=10,iou_weight=1,predict_iou=True,max_optimizer_updates=updates),
   parent_checkpoint=str(PARENT),parent_sha256=protocol()['parent_sha256'],parent_optimizer_step=parent['global_step'],warm_started=True,branch=branch)
  start=0;history=[];restart=out/'training_state.pt'
  if restart.exists():
   ck=torch.load(restart,map_location='cpu',weights_only=True);assert ck['parent_sha256']==base['parent_sha256'] and ck['branch']==branch
   model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['global_step'];history=ck['history'];sampler.rng.bit_generator.state=ck['sampler_state'];sampler.counts=ck['sampling_counts']
   torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
  def evaluate(step,kind="interval"):
   cuda_rng=torch.cuda.get_rng_state_all();cpu_rng=torch.get_rng_state();m=validate(model,validation);torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(cuda_rng)
   row=dict(step=step,kind=kind,branch=branch,**m);history.append(row);atomic(out/'validation_history.json',history);print('VALIDATION',json.dumps(row),flush=True);model.train();return m
  metrics=evaluate(start,"resume_baseline" if start else "initial_baseline")
  if start==0 and abs(metrics['val_prior_l1']-parent['val_prior_l1'])>1e-4:raise RuntimeError('Frozen parent validation baseline did not reproduce')
  state('training_'+branch,optimizer_step=start,target_updates=updates)
  model.train()
  for step in range(start,updates):
   ep,t=sampler.draw(step);q,im,y,pad,iou=batch_from(bank,ep,t);opt.zero_grad(set_to_none=True)
   pred,mu,lv=model(q,im,y,pad);loss,l1,kl=objective(pred[...,:7],y,pad,mu,lv,10);loss=loss+torch.nn.functional.mse_loss(pred[:,0,7],iou)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();done=step+1
   if done%100==0:
    metrics=evaluate(done);state('training_'+branch,optimizer_step=done,target_updates=updates,validation=metrics)
   if done in [1000,2000] or done==updates:
    checkpoint=dict(base,model=model.state_dict(),epoch=0,global_step=done,fine_tune_step=done,**metrics)
    temp=out/f'step_{done}.tmp';torch.save(checkpoint,temp);temp.replace(out/f'step_{done}.pt')
    saved=dict(checkpoint,optimizer=opt.state_dict(),history=history,sampler_state=sampler.rng.bit_generator.state,sampling_counts=sampler.counts,
               torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all());temp=out/'training_state.tmp';torch.save(saved,temp);temp.replace(restart)
  assert sampler.counts['background']+sampler.counts['repair']+sampler.counts['protection']==updates*32
  if branch=='B' and updates%5==0:assert [sampler.counts[k] for k in ['background','repair','protection']]==[updates*32*.6,updates*32*.2,updates*32*.2]
  atomic(result,dict(branch=branch,optimizer_updates=updates,learning_rate=1e-5,train_episodes=len(ids),validation_episodes=50,sampling_counts=sampler.counts,
     frozen_normalization=True,initial_weights_exact_parent=True,validation_intervals=[r['step'] for r in history if r['kind']=='interval'],parent_sha256=base['parent_sha256'],checkpoint_sha256={str(s):sha(out/f'step_{s}.pt') for s in [1000,2000] if (out/f'step_{s}.pt').exists()}))
  del model,opt;torch.cuda.empty_cache()
 atomic(DEST/'training_complete.json',dict(branches=list(branches),updates_per_branch=updates,shared_immutable_bank=True))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--branches',nargs='+',default=['A','B']);p.add_argument('--updates',type=int,default=2000);a=p.parse_args();run(a.branches,a.updates)
