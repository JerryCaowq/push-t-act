"""Evaluate the released A policy on its recorded 50 simulation cases."""
import argparse,hashlib,json
from pathlib import Path
from circle_rollout import load_policy,rollout
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--indices',type=int,nargs='+',default=list(range(50)));p.add_argument('--video',action='store_true');a=p.parse_args()
expected='7ad83f614285270e7ae9d0785b65b1d6a60f3d3ab6f7c4aab18897e0fd4b7a3e'
assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==expected,'Unexpected weights'
jobs=json.loads((Path(__file__).resolve().parent.parent/'experiment/fresh50_cases.json').read_text())['jobs'];assert all(0<=i<50 for i in a.indices)
loaded=load_policy(a.checkpoint)
for i in a.indices:
 j=jobs[i];rollout(j,str(a.checkpoint),a.output/str(j['seed']),video=a.video,loaded=loaded)
