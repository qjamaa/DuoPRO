"""Reload reported main/grouped/same-training ML models and replay saved test inputs."""
from pathlib import Path
import argparse,json
import joblib,numpy as np,pandas as pd
from scipy import sparse
import feature_model as m
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cohort',choices=['main','grouped','same_training','common'],default='main');ap.add_argument('--dataset',choices=['internal','external','rp1383'],default='internal');ap.add_argument('--algorithm',choices=['catboost','lgbm'],default='catboost');ap.add_argument('--seed',type=int,choices=[2025,2026,2027],default=2025);ap.add_argument('--output',required=True);args=ap.parse_args()
 assert args.cohort!='same_training' or args.algorithm=='catboost'
 assert args.dataset=='internal' or args.cohort=='main'
 if args.cohort=='common':
  protocol=read('data/common375_protocol.json');split=next(s for s in protocol['splits'] if s['seed']==args.seed);all_rows=protocol['rows'];filename=f'{args.algorithm}_seed{args.seed}.joblib'
 elif args.cohort=='grouped':
  split=next(s for s in read('data/ml_grouped_splits.json') if s['seed']==args.seed);filename=f'{args.algorithm}_seed{args.seed}.joblib'
 else:
  split=next(s for s in read('data/ml_record_splits.json') if s['seed']==args.seed);filename=f'{args.algorithm}_{args.seed}.joblib'
 if args.cohort!='common':all_rows=read('data/ml_original_2832.json')
 if args.dataset=='external':rows=pd.DataFrame(read('results/S1/external_inputs.json'))
 elif args.dataset=='rp1383':
  rows=pd.read_csv(ROOT/'data/rp1383_ml_inputs.csv');rows['recovered_index']=rows.SampleID.astype(str)
  source=pd.read_csv(ROOT/'data/rp1383_source_inputs.csv');labels=dict(zip(source.SampleID.astype(str),source.label.astype(int)));rows['label']=rows.recovered_index.map(labels)
  assert rows['label'].notna().all()
 else:rows=pd.DataFrame([all_rows[i] for i in split['test']])
 bundle=joblib.load(ROOT/f'models/ml/{args.cohort}/{filename}');prep=bundle['preprocessing'];model=bundle['model']
 text=prep['vectorizer'].transform(rows.canonical_smiles.astype(str));desc=m.build_descriptors(rows);categories=m.normalized_categories(rows)
 if args.algorithm=='catboost':
  x=pd.DataFrame(np.hstack([text.toarray().astype(np.float32),desc]),columns=prep['numeric_columns'])
  for k in m.CATEGORICAL_COLUMNS:x[k]=categories[k].to_numpy()
 else:
  x=sparse.hstack([text,sparse.csr_matrix(desc),prep['category_encoder'].transform(categories)],format='csr',dtype=np.float32)
 q=model.predict_proba(x)[:,1];out=Path(args.output);assert not out.exists(),'Use a new output path.';out.parent.mkdir(parents=True,exist_ok=True)
 pd.DataFrame(dict(recovered_index=rows.recovered_index,label=rows.label,probability=q)).to_csv(out,index=False)
 print(out)
if __name__=='__main__':main()
