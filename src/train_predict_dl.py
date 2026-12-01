"""Train and replay reported DL configurations with cached ESM representations."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='4'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from graph_model import ComponentDataset,ComponentDMPNNESM2Classifier,MoleculeFeatureStore,collate_component_batch
from graph_training import evaluate,train_epoch
from training_utils import set_seed,apply_balance_strategy

ROOT=Path(__file__).resolve().parents[1]
def read(n):return json.loads((ROOT/n).read_text(encoding='utf-8'))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['predict','train']);parser.add_argument('--task',default='main_full_normal_2025');parser.add_argument('--dataset',choices=['internal','external','rp1383'],default='internal');parser.add_argument('--device',default='cpu');parser.add_argument('--limit',type=int);parser.add_argument('--output',required=True);args=parser.parse_args()
 configurations=read('settings/dl.json')['tasks']+read('settings/common_dl.json')['tasks']
 tasks={'{cohort}_{mode}_{balance}_{seed}'.format(**t):t for t in configurations};assert args.task in tasks
 task=tasks[args.task];seed=task['seed']
 assert args.dataset=='internal' or (args.action=='predict' and task['cohort']=='main')
 if task['cohort']=='common':
  protocol=read('data/common375_protocol.json');rows=protocol['rows'];sp=next(s for s in protocol['splits'] if s['seed']==seed)
 else:
  rows=read('data/dl_corrected_3761.json');sp=next(s for s in read('data/dl_'+('record' if task['cohort']=='main' else 'grouped')+'_splits.json') if s['seed']==seed)
 out=Path(args.output).resolve();assert not out.exists(),'Choose a new output path; saved checkpoints are not overwritten.'
 if args.action=='train':assert args.limit is None,'Training cannot truncate the reported data.'
 torch.set_num_threads(4);set_seed(seed);device=torch.device(args.device)
 vectors=torch.load(ROOT/'data/esm2_training_pooled.pt',map_location='cpu',weights_only=False)
 if args.action=='predict':
  cp=torch.load(ROOT/f'models/dl/{args.task}/best.pt',map_location='cpu',weights_only=False)
  if args.dataset=='external':
   rr=read('results/S1/external_inputs.json');vectors.update(torch.load(ROOT/'data/esm2_external_pooled.pt',map_location='cpu',weights_only=False))
  elif args.dataset=='rp1383':
   rr=read('data/rp1383_dl_inputs.json');vectors.update(torch.load(ROOT/'data/esm2_rp_pooled.pt',map_location='cpu',weights_only=False))
  else:rr=[rows[i] for i in sp['test']]
  rr=rr[:args.limit] if args.limit else rr;store=MoleculeFeatureStore(rr)
  ds=ComponentDataset(rr,vectors,store,cp['descriptor_mean'],cp['descriptor_std'])
  loader=DataLoader(ds,batch_size=32,shuffle=False,collate_fn=collate_component_batch)
  net=ComponentDMPNNESM2Classifier(40,128,3,.2,task['mode'],force_no_e3_interaction=False).to(device)
  net.load_state_dict(cp['model_state_dict'],strict=True)
  result,predictions=evaluate(net,loader,device)
  out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(task=task,metrics=result,predictions=predictions),indent=2),encoding='utf-8');print(out);return
 # Original validation-only selection and training rule. Test data never selects epoch.
 store=MoleculeFeatureStore(rows)
 torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 groups={k:[rows[i] for i in sp[k]] for k in ('train','validation')}
 mean,std=store.fit_descriptor_scaler(groups['train']);groups['train'],weight=apply_balance_strategy(groups['train'],task['balance'],seed)
 generator=torch.Generator().manual_seed(seed)
 loaders={k:DataLoader(ComponentDataset(v,vectors,store,mean,std),batch_size=32,shuffle=k=='train',generator=generator if k=='train' else None,collate_fn=collate_component_batch,num_workers=0) for k,v in groups.items()}
 net=ComponentDMPNNESM2Classifier(40,128,3,.2,task['mode'],force_no_e3_interaction=False).to(device)
 optimizer=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
 scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=5,min_lr=1e-6)
 pos_weight=torch.tensor(weight,device=device,dtype=torch.float32) if weight is not None else None
 best=-1.;stale=0;history=[];out.mkdir(parents=True)
 for epoch in range(1,101):
  loss=float(train_epoch(net,loaders['train'],optimizer,device,pos_weight));result,_=evaluate(net,loaders['validation'],device);value=float(result['auc'])
  if value>best+1e-8:
   best=value;stale=0
   torch.save(dict(model_state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},descriptor_mean=mean,descriptor_std=std,ablation=task['mode'],balance=task['balance'],seed=seed,epoch=epoch,validation_auc=value,force_no_e3_interaction=False),out/'best.pt')
  else:stale+=1
  scheduler.step(value);history.append(dict(epoch=epoch,loss=loss,validation_auc=value));print(epoch,value,flush=True)
  (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
  if stale>=15:break
if __name__=='__main__':main()
