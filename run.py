"""Paired stress benchmark: direct LLM, calculator, and selective verification."""
import argparse, hashlib, json, random, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from core import eligible, variants, render, number, same, evaluate_outputs, VARIANTS
from backend import Backend

URL='https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/'
SEED=42
THRESHOLDS=[0,.25,.5,.6,.7,.8,.9,.95,1,1.01]

def load(root,split):
    path=root/f'{split}.json'
    if not path.exists():
        root.mkdir(parents=True,exist_ok=True)
        print(f'Downloading {split}.json from official FinQA repository',flush=True)
        r=requests.get(URL+path.name,timeout=90);r.raise_for_status();path.write_bytes(r.content)
    data=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data,list): raise ValueError('Expected FinQA JSON list')
    return data,hashlib.sha256(path.read_bytes()).hexdigest()

def report_id(row): return str(row['id']).rsplit('-',1)[0]
def sample(data,n,seed,exclude):
    candidates=[r for r in data if eligible(r) and report_id(r) not in exclude]
    rng=random.Random(seed);rng.shuffle(candidates);chosen=[];seen=set()
    for r in candidates:
        group=report_id(r)
        if group in seen:continue
        chosen.append(r);seen.add(group)
        if len(chosen)==n:break
    if len(chosen)!=n:raise ValueError(f'Only {len(chosen)} eligible distinct reports for requested {n}')
    return chosen,len(candidates)

def metrics(df,error_cost=100,review_cost=5):
    n=len(df); answered=int(df.answered.sum());correct=int(df.correct.sum());errors=answered-correct
    return {'n':n,'answered':answered,'correct':correct,'errors':errors,'coverage':answered/n,'original_answer_success':correct/n,'selective_error':errors/answered if answered else np.nan,'incorrect_acceptance':errors/n,'cost_per_100':100*(error_cost*errors+review_cost*(n-answered))/n}

def policies(raw,threshold):
    frames=[]
    for method,col in [('direct_llm','direct'),('calculator','calculator'),('verified_agreement','verified'),('selective_agent','verified')]:
        f=raw.copy(); f['method']=method;f['answer']=pd.to_numeric(f[col],errors='coerce').astype(float)
        if method=='selective_agent':f.loc[f.score<threshold,'answer']=np.nan
        f['answered']=f.answer.notna();f['correct']=[same(a,g) if ok else False for a,g,ok in zip(f.answer,f.gold,f.answered)];frames.append(f)
    return pd.concat(frames,ignore_index=True)

def risk_curve(raw,ec,rc):
    rows=[]
    for t in THRESHOLDS:
        f=raw.copy();f['answered']=f.verified.notna()&(f.score>=t);f['correct']=[same(a,g) if ok else False for a,g,ok in zip(f.verified,f.gold,f.answered)]
        rows.append(dict(threshold=t,**metrics(f,ec,rc)))
    return pd.DataFrame(rows)

def bootstrap(test,threshold,n,seed,ec,rc):
    # All five variants are paired; resample whole original-question/report clusters.
    f=policies(test,threshold);f=f[f.method.isin(['direct_llm','selective_agent'])].copy()
    f['loss']=np.where(f.answered,np.where(f.correct,0,ec),rc)
    f['incorrect']=f.answered&~f.correct
    agg=f.groupby(['qid','method'])[['loss','incorrect','answered','correct']].mean().unstack('method')
    rng=np.random.default_rng(seed);rows=[]
    for k in ['loss','incorrect','answered','correct']:
        dif=(agg[k]['selective_agent']-agg[k]['direct_llm']).to_numpy(); draws=dif[rng.integers(0,len(dif),(n,len(dif)))].mean(1);lo,hi=np.quantile(draws,[.025,.975]);rows.append(dict(metric=k,delta=dif.mean(),ci_lower=lo,ci_upper=hi))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,default=Path('data'));ap.add_argument('--out',type=Path,default=Path('results'));ap.add_argument('--cache',type=Path,default=Path('.cache'));ap.add_argument('--provider',choices=['ollama','api'],default='ollama');ap.add_argument('--model',default='qwen2.5:7b');ap.add_argument('--base-url');ap.add_argument('--dev-n',type=int,default=12);ap.add_argument('--test-n',type=int,default=24);ap.add_argument('--bootstrap',type=int,default=500);ap.add_argument('--error-cost',type=float,default=100);ap.add_argument('--review-cost',type=float,default=5);ap.add_argument('--seed',type=int,default=SEED);ap.add_argument('--num-ctx',type=int,default=8192);ap.add_argument('--clean-only',action='store_true',help='Fast diagnostic only; not a stress benchmark');args=ap.parse_args()
    if min(args.dev_n,args.test_n,args.bootstrap)<2 or not 0<args.review_cost<args.error_cost:ap.error('Use >=2 reports/replicates and 0 < review cost < error cost.')
    out=args.out;out.mkdir(parents=True,exist_ok=True);dev,dh=load(args.data,'dev');test,th=load(args.data,'test');d,dn=sample(dev,args.dev_n,args.seed,set());t,tn=sample(test,args.test_n,args.seed+1,{report_id(r) for r in d})
    base=args.base_url or ('http://localhost:11434' if args.provider=='ollama' else 'https://api.openai.com/v1')
    conditions=('clean',) if args.clean_only else VARIANTS
    backend=Backend(args.provider,args.model,base,args.cache,num_ctx=args.num_ctx);rows=[];start=time.monotonic();total=(len(d)+len(t))*len(conditions);i=0
    for split,chosen in [('dev',d),('test',t)]:
        for r in chosen:
            qid=hashlib.sha256(str(r['id']).encode()).hexdigest()[:20];gold=number(r['qa']['exe_ans']);vseed=int(hashlib.sha256(f'{args.seed}:{qid}'.encode()).hexdigest()[:12],16)
            for variant,lines in variants(r,vseed).items():
                if variant not in conditions: continue
                context=render(lines,compact=True);question=r['qa']['question'];i+=1
                direct=backend.ask('direct',question,context);plan=backend.ask('program',question,context);res=evaluate_outputs(direct,plan,lines)
                rows.append(dict(split=split,qid=qid,variant=variant,gold=gold,**{k:v for k,v in res.items() if k!='refs'},evidence_refs=json.dumps(res['refs'])));print(f'[{i}/{total}] {split} {variant}: {res["reason"]} | new calls={backend.calls}, cache hits={backend.hits}',flush=True)
    raw=pd.DataFrame(rows);raw.to_csv(out/'paired_predictions.csv',index=False)
    dev_curve=risk_curve(raw[raw.split=='dev'],args.error_cost,args.review_cost);dev_curve.to_csv(out/'dev_thresholds.csv',index=False)
    # Minimize development cost; break ties by greater coverage, then lower threshold.
    threshold=float(dev_curve.sort_values(['cost_per_100','coverage','threshold'],ascending=[True,False,True]).iloc[0].threshold)
    dev_test=raw[raw.split=='test'];f=policies(dev_test,threshold);results=[]
    for method,g in f.groupby('method'):
        for variant,h in [('all',g),*g.groupby('variant')]:results.append(dict(method=method,variant=variant,**metrics(h,args.error_cost,args.review_cost)))
    m=pd.DataFrame(results);m.to_csv(out/'metrics.csv',index=False)
    curve=risk_curve(dev_test,args.error_cost,args.review_cost);curve.to_csv(out/'test_risk_coverage.csv',index=False)
    dev_test.groupby(['variant','reason']).size().rename('count').reset_index().to_csv(out/'failure_reasons.csv',index=False)
    bootstrap(dev_test,threshold,args.bootstrap,args.seed,args.error_cost,args.review_cost).to_csv(out/'paired_bootstrap.csv',index=False)
    # Sensitivity at the frozen development-selected policy; no test retuning.
    sensitivity=[]
    for ec in [25,50,100,200,500]:
        for method,g in f.groupby('method'):sensitivity.append(dict(error_cost=ec,review_cost=args.review_cost,method=method,**metrics(g,ec,args.review_cost)))
        sensitivity.append(dict(error_cost=ec,review_cost=args.review_cost,method='review_all',cost_per_100=100*args.review_cost))
    pd.DataFrame(sensitivity).to_csv(out/'cost_sensitivity.csv',index=False)
    manifest=dict(model=args.model,provider=args.provider,seed=args.seed,dev_n=len(d),test_n=len(t),eligible_dev_candidates=dn,eligible_test_candidates=tn,dev_sha256=dh,test_sha256=th,threshold=threshold,error_cost=args.error_cost,review_cost=args.review_cost,bootstrap=args.bootstrap,variants=list(conditions),num_ctx=args.num_ctx,protocol_version=3,new_model_calls=backend.calls,cache_hits=backend.hits,elapsed_seconds=round(time.monotonic()-start,1),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,note='FinQA numerical eligible subset; original-answer retention under artificial corruption, not counterfactual truth or proof of evidence insufficiency.')
    if getattr(backend,'diagnostics',None): pd.DataFrame(backend.diagnostics).to_csv(out/'inference_diagnostics.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');from report import build;build(out)
    print(m[m.variant=='all'].to_string(index=False));print('Selected threshold:',threshold,'| results:',out.resolve())
if __name__=='__main__':main()
