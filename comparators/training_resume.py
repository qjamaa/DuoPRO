"""每轮原子保存训练状态，支持重启后按原随机状态续训。"""
import os
import hashlib
import os
import random
from pathlib import Path
import numpy as np
import torch


def protocol_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_resume(path, model, optimizer, progress, protocol, scheduler=None, generators=None):
    state = {'protocol_sha256':protocol_hash(protocol), 'model':model.state_dict(),
             'optimizer':optimizer.state_dict(), 'progress':progress,
             'torch_rng':torch.get_rng_state(), 'numpy_rng':np.random.get_state(),
             'python_rng':random.getstate(),
             'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             'scheduler':scheduler.state_dict() if scheduler else None,
             'generators':{k:g.get_state() for k,g in (generators or {}).items()}}
    temporary=Path(str(path)+'.partial')
    torch.save(state,temporary)
    os.replace(temporary,path)


def load_resume(path, model, optimizer, protocol, scheduler=None, generators=None):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['protocol_sha256']!=protocol_hash(protocol):
        raise ValueError('Resume checkpoint belongs to a different frozen protocol')
    model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    if scheduler is not None:scheduler.load_state_dict(state['scheduler'])
    for k,g in (generators or {}).items():g.set_state(state['generators'][k])
    torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    if state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['progress']
