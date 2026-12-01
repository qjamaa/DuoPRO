from pathlib import Path
import hashlib,random
import numpy as np
import torch

def save_resume(path,model,opt,progress,protocol):
 # Deliberately do not call CUDA RNG APIs, even if CUDA is visible in this runtime.
 state={'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),'model':model.state_dict(),'optimizer':opt.state_dict(),'progress':progress,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()}
 tmp=Path(str(path)+'.partial');torch.save(state,tmp);tmp.replace(path)

def load_resume(path,model,opt,protocol):
 state=torch.load(path,map_location='cpu',weights_only=False)
 assert state['protocol_sha256']==hashlib.sha256(protocol.read_bytes()).hexdigest()
 model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng']);return state['progress']
