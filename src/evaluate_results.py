"""Recalculate the reported results from packaged saved predictions. No training."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def csvrows(p):
 with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def auc(y,p):
 y=np.asarray(y,int);p=np.asarray(p,float)
 a=p[y==1,None];b=p[y==0][None,:]
 return float(((a>b)+.5*(a==b)).mean())
def metrics(y,p):
 y=np.asarray(y,int);p=np.asarray(p,float);q=p>=.5
 tp=int(np.sum(q&(y==1)));fp=int(np.sum(q&(y==0)));fn=int(np.sum(~q&(y==1)));tn=int(np.sum(~q&(y==0)))
 z=np.clip(p,1e-15,1-1e-15)
 return dict(auroc=auc(y,p),accuracy=float((q==y).mean()),precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,logloss=float(-(y*np.log(z)+(1-y)*np.log(1-z)).mean()),brier=float(((p-y)**2).mean()),TP=tp,FN=fn,TN=tn,FP=fp,confident_errors=int(np.sum(((y==0)&(p>=.99))|((y==1)&(p<=.01)))))
def sigmoid(z):return np.exp(-np.logaddexp(0,-z))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',default='verification/results.json');parser.add_argument('--skip-hashes',action='store_true');args=parser.parse_args()
 report={};checks=[]
 def check(name,actual,expected,tol=1e-10):
  assert np.allclose(actual,expected,atol=tol,rtol=0),(name,actual,expected)
  checks.append(name)
 manifest=ROOT/'manifest.json'
 if manifest.exists() and not args.skip_hashes:
  for e in read('manifest.json'):
   assert hashlib.sha256((ROOT/e['file']).read_bytes()).hexdigest()==e['sha256'],e['file']
  print('All packaged file hashes match.')
 p=np.load(ROOT/'results/main_predictions.npz')
 for cohort,counts in [('internal',(567,198)),('rp1383',(1383,748))]:
  y=p[cohort+'_labels'];check(cohort+' counts',[len(y),sum(y)],counts)
  probs={k:p[cohort+'_'+k+'_ensemble'] for k in ('ml','dl')};probs['fusion']=.6*probs['ml']+.4*probs['dl']
  for k in ('ml','dl'):check(cohort+' '+k+' seed averaging',probs[k],np.mean([p[f'{cohort}_{k}_{s}'] for s in (2025,2026,2027)],axis=0),1e-12)
  report[cohort]={k:metrics(y,v) for k,v in probs.items()}
  expected={'internal':[.9109112808305269,.8954449645506556,.9128411486140532],'rp1383':[.6096656701334793,.6235146743020759,.6279780201271633]}[cohort]
  # Published four-decimal values, not invented precision.
  check(cohort+' manuscript AUROC',[report[cohort][k]['auroc'] for k in ('ml','dl','fusion')],[round(x,4) for x in expected],.00005001)
  reference='ml' if cohort=='internal' else 'dl'
  def credit(q):
   x=q[y==1,None];z=q[y==0][None,:];return (x>z)+.5*(x==z)
  delta=credit(probs['fusion'])-credit(probs[reference])
  out=dict(improved_pairs=int((delta>0).sum()),harmed_pairs=int((delta<0).sum()),net_score=float(delta.sum()),auroc_increment=float(delta.mean()))
  expected=next(r for r in read('results/S5/pair_accounting.json') if r['dataset']==cohort)
  for k,v in out.items():check(cohort+' pair '+k,v,expected[k])
  report[cohort]['fusion_pair_accounting']=out
 y=p['internal_labels']
 report['internal_per_seed']={k:[metrics(y,p[f'internal_{k}_{s}']) for s in (2025,2026,2027)] for k in ('ml','lgbm','dl','same_training_catboost')}
 ext=csvrows('results/S1/external_predictions.csv');ey=[int(r['label']) for r in ext]
 check('external50 counts',[len(ext),sum(ey)],[50,24]);summary=read('results/S1/external_summary.json')
 report['external50']={k:metrics(ey,[float(r[k]) for r in ext]) for k in ('ml','dl','fusion')}
 for k in ('ml','dl','fusion'):check('external50 '+k,report['external50'][k]['auroc'],summary['metrics'][k]['auroc'])
 check('external50 fixed fusion',[float(r['fusion']) for r in ext],[.6*float(r['ml'])+.4*float(r['dl']) for r in ext])
 # Benchmark375: per-seed metrics, then sample SD.
 records=csvrows('results/S3/comparison_predictions.csv');saved=csvrows('results/S3/comparison_metrics.csv');benchmark=[]
 for row in saved:
  rr=[r for r in records if r['model']==row['model'] and r['seed']==row['seed']]
  check('benchmark375 '+row['model']+' '+row['seed']+' count',len(rr),375)
  result=metrics([int(r['label']) for r in rr],[float(r['probability']) for r in rr])
  for k in ('auroc','accuracy','precision','recall','f1'):check('benchmark '+row['model']+' '+row['seed']+' '+k,result[k],float(row[k]))
  benchmark.append(dict(model=row['model'],seed=int(row['seed']),**result))
 report['benchmark375']=benchmark
 # Retrained DL suites and ML suites.
 dl=csvrows('results/dl_42_runs.csv');dl_metrics=[]
 for task in read('settings/dl.json')['tasks']:
  rr=[r for r in dl if all(str(r[k])==str(task[k]) for k in task)]
  assert len(rr) in (567,571),(task,len(rr))
  dl_metrics.append(dict(**task,**metrics([int(r['label']) for r in rr],[float(r['probability']) for r in rr])))
 report['dl_42_runs']=dl_metrics
 ml_metrics=[]
 for f in sorted((ROOT/'models/ml/ablations_balance').glob('*_predictions.csv')):
  rr=csvrows(f.relative_to(ROOT));result=metrics([int(r['label']) for r in rr],[float(r['probability']) for r in rr])
  saved=read(f.with_name(f.name.replace('_predictions.csv','.json')).relative_to(ROOT))
  check('ML '+f.stem,result['auroc'],saved['test_metrics']['auc'])
  ml_metrics.append(dict(run=f.stem,**result))
 report['ml_54_runs']=ml_metrics
 # Grouped ML uses the corrected-label grouped runs matched to paper Table 3.
 labels={str(r['recovered_index']):int(r['label']) for r in read('data/dl_corrected_3761.json')}
 gm=[]
 for f in sorted((ROOT/'models/ml/grouped').glob('*_predictions.csv')):
  rr=csvrows(f.relative_to(ROOT));yy=[labels[r['recovered_index']] for r in rr]
  check('grouped571 positives '+f.stem,sum(yy),199)
  gm.append(dict(run=f.stem,**metrics(yy,[float(r['probability']) for r in rr])))
 report['grouped_ml']=gm
 for algo,expected in [('catboost',.8657),('lgbm',.8529)]:
  check('grouped manuscript '+algo,np.mean([r['auroc'] for r in gm if r['run'].startswith(algo)]),expected,.00005001)
 # S6 pair counts, at ensemble and all-three-seeds levels.
 pairs=csvrows('results/S6/pair_complementarity.csv');sources=csvrows('results/S6/source_complementarity.csv')
 comp={k:sum(r[k]=='True' for r in pairs) for k in ('ml_only','dl_only','ml_all_seeds','dl_all_seeds')}
 check('S6 pair counts',list(comp.values()),[182,245,52,47])
 check('S6 both directions papers',[sum(int(r['ml_only'])>0 and int(r['dl_only'])>0 for r in sources),sum(int(r['ml_all_seeds'])>0 and int(r['dl_all_seeds'])>0 for r in sources)],[20,5])
 report['S6']=comp
 # Protein coverage uses actual inputs and the training partition of each seed.
 pool=read('data/dl_corrected_3761.json');rp=read('data/rp1383_dl_inputs.json')
 ml_pool=read('data/ml_original_2832.json');ml_rp=csvrows('data/rp1383_ml_inputs.csv')
 coverage=[]
 for model,expected in [('ml',[730,729,731]),('dl',[797,796,798])]:
  for position,(split,n) in enumerate(zip(read('data/'+model+'_record_splits.json'),expected)):
   training=[(ml_pool if model=='ml' else pool)[i] for i in split['train']]
   fields=['target_recovered','e3_ligase'] if model=='ml' else ['target_sequence_key','e3_sequence_key']
   records=ml_rp if model=='ml' else rp
   unseen={field:sum(row[field] not in {item[field] for item in training} for row in records) for field in fields}
   expected_unseen=[([498,513,498][position]),38] if model=='ml' else [411,20]
   check('S7 actual-input unseen '+model+str(split['seed']),list(unseen.values()),expected_unseen)
   known={(item['target_sequence_key'],item['e3_sequence_key']) for item in training}
   count=sum((row['target_sequence_key'],row['e3_sequence_key']) in known for row in rp)
   check('S7 paired sequence '+model+str(split['seed']),count,n)
   coverage.append(dict(model=model,seed=split['seed'],unseen=unseen,rp_records_with_seen_pair=count))
 report['S7']=dict(reference='Actual per-seed training records and model input fields',per_seed_training_coverage=coverage)
 nearest=csvrows('results/S7/nearest.csv')
 for row in read('results/S7/similarity_summary.json'):
  rr=[r for r in nearest if r['cohort']==row['cohort'] and r['reference']==row['reference'] and int(r['seed'])==row['seed']]
  check('S7 median '+str((row['cohort'],row['reference'],row['seed'],row['metric'])),float(np.median([float(r[row['metric']]) for r in rr])),row['median'])
 # S8: weighted mean of SCORES, sigmoid only afterwards. Fixed target adjustment
 # is the TRAIN-column mean minus the TRAIN-weighted overall mean.
 target={};ensembles={}
 for seed in (2025,2026,2027):
  g=np.load(ROOT/f'results/S8/ml_{seed}.npz');grid=g['grid'];rowmean=grid@g['weights'];h=grid[g['train']].mean(0)-rowmean[g['train']].mean()
  check('ML S8 rowmean '+str(seed),rowmean,g['row_mean'],1e-9)
  outputs={'native':grid[np.arange(len(grid)),g['actual']],'fixed_target':rowmean+h[g['actual']],'no_specified_target':rowmean}
  for cohort,ix in [('internal',g['test']),('rp1383',np.arange(2832,4215))]:
   for name,z in outputs.items():ensembles.setdefault(('ml',cohort,name),[]).append(sigmoid(z[ix]))
  g=np.load(ROOT/f'results/S8/dl_{seed}.npz');grid=g['grid'];rowmean=grid@g['weights'];h=grid[:2967].mean(0)-rowmean[:2967].mean()
  check('DL S8 h '+str(seed),h,g['h'],1e-9)
  outputs={'native':grid[np.arange(len(grid)),g['columns']],'fixed_target':rowmean+h[g['columns']],'no_specified_target':rowmean}
  for cohort,ix in [('internal',slice(2967,3534)),('rp1383',slice(3534,None))]:
   for name,z in outputs.items():ensembles.setdefault(('dl',cohort,name),[]).append(sigmoid(z[ix]))
 for (model,cohort,name),values in ensembles.items():
  q=np.mean(values,axis=0);target['/'.join((model,cohort,name))]=metrics(p[cohort+'_labels'],q)
  if name=='native':check('S8 native replay '+model+cohort,q,p[cohort+'_'+model+'_ensemble'],5e-6)
 for key,value in {'ml/internal/fixed_target':.9082,'ml/rp1383/fixed_target':.6141,'ml/internal/no_specified_target':.9046,'ml/rp1383/no_specified_target':.5465,'dl/internal/fixed_target':.8426,'dl/rp1383/fixed_target':.6172,'dl/internal/no_specified_target':.7710,'dl/rp1383/no_specified_target':.5031}.items():check('S8 '+key,target[key]['auroc'],value,.00005001)
 report['S8']=target
 for path,count in [('results/S9/ldha_predictions.csv',19),('results/S10/ido1_predictions.csv',46)]:
  rr=csvrows(path);check(path+' count',len(rr),count)
  for model in ('ml','dl'):check(path+' mean '+model,[float(r[model+'_mean']) for r in rr],[np.mean([float(r[f'{model}_{s}']) for s in (2025,2026,2027)]) for r in rr])
  idx={str(x):i for i,x in enumerate(p['rp1383_ids'])}
  for model in ('ml','dl'):check(path+' current model '+model,[float(r[model+'_mean']) for r in rr],[p['rp1383_'+model+'_ensemble'][idx[r['sample_id']]] for r in rr],1e-7)
 report['checks_passed']=checks;report['training_rerun']=False
 out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(f'PASS: {len(checks)} checks. Saved-prediction recalculation only; no training. Report: {out}')
if __name__=='__main__':main()
