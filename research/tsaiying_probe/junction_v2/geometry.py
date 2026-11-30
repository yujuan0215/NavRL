from pathlib import Path
import importlib.util
import os
import torch

DEFAULT_LAYOUT=Path(os.environ.get('JUNCTION_LAYOUT_PATH',
    '/workspace/shared-scene-settings-20261129/warehouse/layout.py'
    if Path('/workspace/shared-scene-settings-20261129/warehouse/layout.py').is_file()
    else '/home/r14922114/Desktop/isaacsim-workspace/shared-scene-settings-20261129/warehouse/layout.py'))


def load_layout(path=DEFAULT_LAYOUT):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location('shared_warehouse_layout',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def ray_box(p,q,boxes):
    d=q-p
    safe=torch.where(d.abs()<1e-8,torch.ones_like(d),d)
    t0=(boxes[...,:2]-p[...,None,:])/safe[...,None,:]
    t1=(boxes[...,2:]-p[...,None,:])/safe[...,None,:]
    lo=torch.minimum(t0,t1);hi=torch.maximum(t0,t1)
    parallel=d[...,None,:].abs()<1e-8
    inside=(p[...,None,:]>=boxes[...,:2])&(p[...,None,:]<=boxes[...,2:])
    lo=torch.where(parallel,torch.full_like(lo,-torch.inf),lo)
    hi=torch.where(parallel,torch.full_like(hi,torch.inf),hi)
    return ((~parallel|inside).all(-1)&(lo.amax(-1).clamp_min(0)<=hi.amin(-1).clamp_max(1))).any(-1)
