"""Create publication-style plots and a generated Markdown report from actual outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import VARIANTS
COLORS=['#53769d','#d97732','#8267ae','#087f79']
NAMES={'direct_llm':'Direct LLM','calculator':'Calculator','verified_agreement':'Verified agreement','selective_agent':'Selective agent','review_all':'Review all'}
ORDER=list(NAMES)[:4]

def build(out):
    out=Path(out);m=pd.read_csv(out/'metrics.csv');curve=pd.read_csv(out/'test_risk_coverage.csv');cost=pd.read_csv(out/'cost_sensitivity.csv');boot=pd.read_csv(out/'paired_bootstrap.csv');manifest=json.loads((out/'manifest.json').read_text());fails=pd.read_csv(out/'failure_reasons.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#243950','text.color':'#243950','figure.facecolor':'#f8fafc','axes.facecolor':'#f8fafc'})
    def save(fig,name):fig.tight_layout(pad=1.6);fig.savefig(out/name,dpi=170,bbox_inches='tight');plt.close(fig)
    conditions=manifest['variants']
    overall=m[m.variant=='all'].set_index('method').loc[ORDER];fig,ax=plt.subplots(figsize=(9,4.6));y=np.arange(4);a=overall.coverage-overall.incorrect_acceptance;b=overall.incorrect_acceptance;c=1-overall.coverage
    ax.barh(y,a,color='#087f79',label='Original answer matched');ax.barh(y,b,left=a,color='#d97732',label='Incorrect accepted');ax.barh(y,c,left=a+b,color='#a1afbd',label='Review / abstain');ax.set_yticks(y,[NAMES[k] for k in ORDER]);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel('Share of evaluation cases');ax.set_title('Decision outcomes across all stress conditions',loc='left',fontweight='bold');ax.legend(loc='lower center',bbox_to_anchor=(.5,-.33),ncol=3,fontsize=8,frameon=False);save(fig,'decision_outcomes.png')
    pivot=m[m.variant!='all'].pivot(index='method',columns='variant',values='incorrect_acceptance').loc[ORDER,list(conditions)];fig,ax=plt.subplots(figsize=(10,4.3));im=ax.imshow(pivot,vmin=0,vmax=1,cmap='Oranges',aspect='auto');ax.set_xticks(range(len(conditions)),[v.replace('_','\n') for v in conditions]);ax.set_yticks(range(4),[NAMES[k] for k in ORDER]);
    for i in range(4):
        for j in range(len(conditions)):ax.text(j,i,f'{pivot.iloc[i,j]:.0%}',ha='center',va='center',color='white' if pivot.iloc[i,j]>.65 else '#243950')
    ax.set_title('Incorrect original-answer acceptance by evidence condition',loc='left',fontweight='bold');fig.colorbar(im,ax=ax,shrink=.8);save(fig,'stress_heatmap.png')
    fig,ax=plt.subplots(figsize=(7.7,4.7));valid=curve.dropna(subset=['selective_error']);ax.plot(valid.coverage,valid.selective_error,'o-',color='#087f79',label='Agreement-gated program');picked=valid[np.isclose(valid.threshold,manifest['threshold'])];ax.scatter(picked.coverage,picked.selective_error,s=90,color='#d97732',label='Development-selected cutoff');ax.set(xlim=(0,1),ylim=(0,1),xlabel='Automated coverage',ylabel='Error among accepted answers');ax.set_title('Risk–coverage trade-off (test)',loc='left',fontweight='bold');ax.legend(frameon=False);save(fig,'risk_coverage.png')
    fig,ax=plt.subplots(figsize=(8.5,4.8));
    for i,(k,g) in enumerate(cost.groupby('method')):ax.plot(g.error_cost,g.cost_per_100,marker='o',label=NAMES[k],color=(COLORS+['#94a3b8'])[i])
    ax.set(xlabel='Hypothetical cost of an incorrect answer',ylabel='Cost per 100 cases');ax.set_title('Decision-cost sensitivity at frozen policy',loc='left',fontweight='bold');ax.legend(fontsize=8,frameon=False);save(fig,'cost_sensitivity.png')
    fig,ax=plt.subplots(figsize=(8,4.4));p=fails.pivot(index='variant',columns='reason',values='count').fillna(0).reindex(conditions).fillna(0);p.plot.bar(stacked=True,ax=ax,colormap='tab20',rot=15);ax.set(xlabel='',ylabel='Test cases');ax.set_title('Verification failure taxonomy',loc='left',fontweight='bold');ax.legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));save(fig,'failure_taxonomy.png')
    sub=boot[boot.metric!='loss'];fig,ax=plt.subplots(figsize=(8,3.6));y=np.arange(len(sub));ax.hlines(y,sub.ci_lower,sub.ci_upper,color='#087f79',lw=2);ax.scatter(sub.delta,y,color='#087f79',zorder=3);ax.axvline(0,color='#64748b',ls='--');ax.set_yticks(y,sub.metric);ax.set_xlabel('Selective agent minus direct LLM (proportion)');ax.set_title('Paired 95% bootstrap intervals',loc='left',fontweight='bold');save(fig,'bootstrap.png')
    lines=['# Observed benchmark results','',f"Model: `{manifest['model']}` ({manifest['provider']}); development reports: {manifest['dev_n']}; held-out reports: {manifest['test_n']}; {len(conditions)} condition(s) per report.",f"Development-selected confidence cutoff: {manifest['threshold']}; error/review costs: {manifest['error_cost']} / {manifest['review_cost']}.",'','| Method | Coverage | Original-answer success | Incorrect acceptance | Selective error | Cost per 100 |','|---|---:|---:|---:|---:|---:|']
    for k,r in overall.iterrows():lines.append(f'| {NAMES[k]} | {r.coverage:.2%} | {r.original_answer_success:.2%} | {r.incorrect_acceptance:.2%} | {r.selective_error:.2%} | {r.cost_per_100:.2f} |')
    lines+=['','The target is agreement with the original FinQA execution answer. Corrupted variants may have a different logically correct answer or may remain answerable. This is not counterfactual accuracy, verified insufficiency detection, or a causal estimate. Review is assumed to resolve errors without additional loss beyond the review cost. Confidence is subjective.','','| Paired difference (agent minus direct) | Estimate | 95% percentile interval |','|---|---:|---:|']
    for r in boot.itertuples():lines.append(f'| {r.metric} | {r.delta:.4f} | [{r.ci_lower:.4f}, {r.ci_upper:.4f}] |')
    lines+=['','Intervals resample entire original-question clusters, conditional on fixed outputs and the selected development cutoff. They do not capture model, prompt, or dataset variation.','','## Figures','']
    for n in ['decision_outcomes','stress_heatmap','risk_coverage','cost_sensitivity','failure_taxonomy','bootstrap']:lines += [f'![{n.replace("_"," ")}]({n}.png)','']
    (out/'SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':build(Path('results'))
