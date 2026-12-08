"""Shared protocol for protected150 expert aggregation and exact-step ACT comparison."""
from circle_task import *
import hashlib,os,time
BASE=ROOT/'results/act_ready700_20261208'
DEST=ROOT/'results/act_protected150_20261208'
PARENT=BASE/'checkpoint/best.pt'
CORE=['circle_task.py','circle_expert_ready.py','circle_collect_ready.py','src/forward_expert.py','src/vision_data.py','act/model.py','act/data.py']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def state(stage,**kw):atomic(DEST/'pipeline_status.json',dict(stage=stage,time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),unix_time=time.time(),pid=os.getpid(),**kw))
def protocol():return read(DEST/'protocol.json')
def check_core():
 for name,value in protocol()['core_sha256'].items():
  if sha(ROOT/name)!=value:raise RuntimeError('Frozen core changed: '+name)
def initialize():
 DEST.mkdir(exist_ok=True)
 if (DEST/'protocol.json').exists():check_core();return protocol()
 approved=read(BASE/'transition_analysis/next_training_plan.json');suite=approved['regression_suite'];perturbed=[]
 rng=np.random.default_rng(2026120811);by={j['seed']:j for j in plan()['test']}
 for i,seed in enumerate(suite['repair']):
  j=dict(by[seed]);delta=np.deg2rad(rng.uniform(1.,3.,2)*rng.choice([-1,1],2));j.update(seed=82100100+i,episode_id=82100100+i,
   theta=float(np.arctan2(np.sin(j['theta']+delta[0]),np.cos(j['theta']+delta[0]))),phi=float(np.arctan2(np.sin(j['phi']+delta[1]),np.cos(j['phi']+delta[1]))),kind='development_perturbation')
  perturbed.append(dict(original_seed=seed,job=j,delta_rad=delta.tolist()))
 bg=latin_jobs(42,82110000,2026120812,'background');fresh=latin_jobs(50,82120000,2026120813,'fresh_test')
 used=read(BASE/'protocol.json')['jobs'];used_seeds={x['job']['seed'] for x in used}|{j['seed'] for j in by.values()}|{j['job']['seed'] for j in perturbed}|{j['seed'] for j in bg}
 assert not used_seeds&{j['seed'] for j in fresh}
 poses={(round(x['job']['theta'],9),round(x['job']['phi'],9)) for x in used}|{(round(x['theta'],9),round(x['phi'],9)) for x in by.values()}|{(round(x['theta'],9),round(x['phi'],9)) for x in bg}|{(round(x['job']['theta'],9),round(x['job']['phi'],9)) for x in perturbed}
 assert not poses&{(round(x['theta'],9),round(x['phi'],9)) for x in fresh}
 p=dict(approved_plan=approved,parent=str(PARENT),parent_sha256=sha(PARENT),repair=suite['repair'],protect_new=suite['protect_new'],protect_common=suite['protect_common'],
  development=plan()['test'],perturbed=perturbed,background=bg,fresh_test=fresh,additional_expert_count=150,branch_updates=2000,learning_rate=1e-5,
  training_seed=42,validation_every=100,development_checkpoints=[1000,2000],
  selection='Hard preservation of12 new successes and6 common successes; maximize repaired9, then heldout expert validation error. Parent remains deployed if neither branch improves safely. Fresh50 results never select checkpoints.',
  core_sha256={name:sha(ROOT/name) for name in CORE},namespaces={n:os.readlink('/proc/self/ns/'+n) for n in ['mnt','user','pid','net']})
 atomic(DEST/'protocol.json',p);atomic(DEST/'fresh_test_plan.json',dict(jobs=fresh,locked_before_collection=True,disjoint_scene_seeds_and_poses=True));return p
