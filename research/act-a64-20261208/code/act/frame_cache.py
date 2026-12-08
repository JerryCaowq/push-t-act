"""Lossless per-episode RGB cache for ACT. Original HDF5 files remain authoritative."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
from .data import normalize

def copy_episode(job):
    index, path, cameras, steps, size, folder = job
    output = Path(folder)/f"{index}.npy"
    tmp = output.with_suffix(".partial")
    with h5py.File(path,"r") as f:
        target = np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint8,shape=(steps,len(cameras),size,size,3))
        for i,camera in enumerate(cameras):
            d = f["observations/images/"+camera]
            for start in range(0,steps,32):
                end = min(start+32,steps)
                target[start:end,i] = d[start:end]
        del target
    tmp.replace(output)
    return index

def build_cache(rows,folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    spec=[dict(seed=r["seed"],path=r["path"],steps=r["steps"],size=r["size"],cameras=r["cameras"]) for r in rows]
    meta=folder/"episodes.json"
    if meta.exists():
        if json.loads(meta.read_text())!=spec:
            raise ValueError("Frame cache dataset mismatch")
    else:
        meta.write_text(json.dumps(spec))
    jobs=[(i,r["path"],r["cameras"],r["steps"],r["size"],str(folder)) for i,r in enumerate(rows) if not (folder/f"{i}.npy").exists()]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for n,_ in enumerate(pool.map(copy_episode,jobs),1):
            if n%100==0: print("Cached episodes",n,"/",len(jobs),flush=True)

class CachedBatches:
    """Pack RGB on CUDA, preserving per-episode sampling and the fixed validation starts."""
    def __init__(self,rows,stats,folder,indices,chunk,samples,batch,training,with_iou=False,image_device="cuda"):
        self.chunk,self.samples,self.batch,self.training=chunk,samples,batch,training
        self.with_iou = with_iou
        if image_device not in ("cuda","cpu"):
            raise ValueError("Image cache device must be cuda or cpu")
        self.image_device = image_device
        self.lengths=np.array([r["steps"] for r in rows])
        self.starts=np.r_[0,np.cumsum(self.lengths[:-1])]
        total=int(self.lengths.sum())
        size=rows[0]["size"]
        if image_device == "cuda":
            self.rgb=torch.empty((total,len(rows[0]["cameras"]),size,size,3),dtype=torch.uint8,device="cuda")
        else:
            self.frame_arrays = []
        qs,ys,ious=[],[],[]
        for i,row,start,length in zip(indices,rows,self.starts,self.lengths):
            frames=np.load(Path(folder)/f"{i}.npy",mmap_mode="c")
            expected=(length,len(row["cameras"]),size,size,3)
            if tuple(frames.shape)!=expected:
                raise ValueError("Incomplete frame cache")
            if self.image_device == "cuda":
                self.rgb[start:start+length].copy_(torch.from_numpy(frames))
            else:
                self.frame_arrays.append(frames)
            with h5py.File(row["path"],"r") as f:
                qs.append(normalize(f["observations/qpos"][:-1],stats,"qpos"))
                ys.append(normalize(f["action"][:],stats,"action"))
                if self.with_iou:
                    ious.append(f["task/iou"][:-1].astype(np.float32))
                # Compare actual cache bytes with both cameras at the same time index.
                t=length//2
                for j,camera in enumerate(row["cameras"]):
                    np.testing.assert_array_equal(frames[t,j],f["observations/images/"+camera][t])
        self.q=torch.from_numpy(np.concatenate(qs)).cuda()
        self.actions=torch.from_numpy(np.concatenate(ys)).cuda()
        self.offsets=torch.arange(chunk,device="cuda")
        if self.with_iou:
            self.current_ious = torch.from_numpy(np.concatenate(ious)).cuda()
    def __iter__(self):
        n=len(self.starts)*self.samples
        order=np.random.permutation(n) if self.training else np.arange(n)
        for start in range(0,n,self.batch):
            idx=order[start:start+self.batch]
            episodes=idx//self.samples
            lengths=self.lengths[episodes]
            t=np.random.randint(lengths) if self.training else ((idx%self.samples+.5)*lengths/self.samples).astype(int)
            pos=torch.as_tensor(self.starts[episodes]+t,device="cuda")
            rem=torch.as_tensor(lengths-t,device="cuda")
            pad=self.offsets[None,:]>=rem[:,None]
            loc=pos[:,None]+torch.minimum(self.offsets[None,:],rem[:,None]-1)
            y=self.actions[loc].masked_fill(pad[:,:,None],0)
            if self.image_device == "cuda":
                images=self.rgb[pos].permute(0,1,4,2,3).contiguous()
            else:
                frames=np.stack([self.frame_arrays[ep][at] for ep,at in zip(episodes,t)])
                images=torch.from_numpy(frames.transpose(0,1,4,2,3).copy()).cuda()
            result = (self.q[pos], images, y, pad)
            if self.with_iou:
                yield (*result, self.current_ious[pos])
            else:
                yield result
