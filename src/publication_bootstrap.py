"""Reproduce S5 source-paper resampling using the stored seed and 10,000 draws."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import json,numpy as np
from evaluate_results import ROOT,read,csvrows,metrics
def main():
 a=np.load(ROOT/'results/main_predictions.npz');meta={r['id']:r for r in csvrows('results/S5/rp_source_metadata.csv')};ids=a['rp1383_ids'].tolist();y=a['rp1383_labels'];kept=np.array([i for i,x in enumerate(ids) if meta[x]['source']]);yy=y[kept]
 ordered=sorted({meta[ids[i]]['source'] for i in kept});assert (len(kept),len(ordered),sum(yy))==(1381,256,746)
 code={s:i for i,s in enumerate(ordered)};codes=np.array([code[meta[ids[i]]['source']] for i in kept]);n=len(ordered)
 expected=read('results/S5/publication_bootstrap.json');draws=np.random.default_rng(expected['bootstrap_seed']).integers(0,n,size=(expected['bootstrap_draws'],n));w=np.zeros(draws.shape,float);np.add.at(w,(np.repeat(np.arange(len(w)),n),draws.ravel()),1)
 pc=np.bincount(codes,weights=yy,minlength=n);nc=np.bincount(codes,weights=1-yy,minlength=n);den=(w@pc)*(w@nc);size=w@(pc+nc);assert (den>0).all()
 values={k:a['rp1383_'+k+'_ensemble'] for k in ('ml','dl')};values['fusion']=.6*values['ml']+.4*values['dl'];pp=np.where(yy==1)[0];nn=np.where(yy==0)[0];sampled={};point={}
 for model,v in values.items():
  q=v[kept];z=np.clip(q,1e-15,1-1e-15);s=(q[pp,None]>q[None,nn])+.5*(q[pp,None]==q[None,nn]);bins=(codes[pp,None]*n+codes[None,nn]).ravel();matrix=np.bincount(bins,weights=s.ravel(),minlength=n*n).reshape(n,n)
  loss=-yy*np.log(z)-(1-yy)*np.log1p(-z)
  sampled[model]=dict(auroc=np.einsum('ij,ij->i',w@matrix,w)/den,logloss=(w@np.bincount(codes,weights=loss,minlength=n))/size,brier=(w@np.bincount(codes,weights=(q-yy)**2,minlength=n))/size);point[model]=metrics(yy,q)
 result=[]
 for e in expected['source_bootstrap']:
  first,second,metric=e['first'],e['second'],e['metric'];ci=np.percentile(sampled[first][metric]-sampled[second][metric],[2.5,97.5]);difference=point[first][metric]-point[second][metric]
  assert np.allclose(ci,e['interval95'],atol=1e-10,rtol=0),(e,ci)
  assert abs(difference-e['difference'])<1e-10
  result.append(dict(first=first,second=second,metric=metric,difference=difference,interval95=ci.tolist()))
 out=ROOT/'verification/publication_bootstrap.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(dict(status='passed',draws=len(w),records=len(kept),sources=n,results=result),indent=2),encoding='utf-8');print('PASS: S5 publication bootstrap, 10,000 draws; all 9 intervals match.')
if __name__=='__main__':main()
