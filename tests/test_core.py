import pytest
from core import *
from run import sample, policies, metrics, risk_curve, bootstrap
import pandas as pd

def record(id='report-1'):
    return {'id':id,'pre_text':['Sales were 120 in 2020.','Unrelated expenses 40.'],'post_text':['Other value 15.'],'table':[['metric','2021','2020'],['sales','180','120']], 'qa':{'question':'What was sales growth?','exe_ans':.5,'gold_inds':{'table_1':'sales'},'program':'subtract(180,120), divide(#0,120)'}}

def plan():return {'steps':[{'op':'subtract','args':['table_1.n0','table_1.n1']},{'op':'divide','args':['@0','table_1.n1']}],'confidence':.9}

def test_numeric_and_program():
    assert number('(1,250)')==-1250 and number('12%')==.12
    assert execute(plan(),evidence(record()),True)[0]==.5

def test_conflict_and_missing():
    lines=evidence(record()); assert execute(plan(),lines+[Line('table_1','sales | 270 | 120')])[0]==.5
    with pytest.raises(ValueError,match='conflicting_evidence'):execute(plan(),lines+[Line('table_1','sales | 270 | 120')],True)
    with pytest.raises(ValueError,match='unknown_evidence_reference'):execute(plan(),[l for l in lines if l.key!='table_1'],True)

def test_no_code_no_unbound_operands():
    for args in [['const:999'],['__import__("os")'],['@0']]:
        with pytest.raises(ValueError):execute({'steps':[{'op':'identity','args':args}]},evidence(record()))
    with pytest.raises(ValueError,match='no_evidence'):execute({'steps':[{'op':'identity','args':['const:1']}]},evidence(record()))

def test_stress_variants_and_crosscheck():
    r=record(); assert eligible(r);v=variants(r,42);assert set(v)==set(VARIANTS)
    assert len(v['support_removed'])==len(v['clean'])-1
    assert len(v['support_conflict'])==len(v['clean'])+1
    assert evaluate_outputs({'answer':.5,'confidence':.8},plan(),v['clean'])['verified']==.5
    assert evaluate_outputs({'answer':.2,'confidence':.8},plan(),v['clean'])['verified'] is None
    assert evaluate_outputs({'answer':.5,'confidence':.8},plan(),v['support_conflict'])['verified'] is None

def test_group_sampling_and_costs():
    rows=[record('a-1'),record('a-2'),record('b-1'),record('c-1')];chosen,_=sample(rows,2,42,{'a'});assert {x['id'] for x in chosen}=={'b-1','c-1'}
    raw=pd.DataFrame([dict(qid='a',variant='clean',gold=1,direct=1,calculator=1,verified=1,score=.9),dict(qid='b',variant='clean',gold=1,direct=2,calculator=2,verified=2,score=.4)])
    f=policies(raw,.8);s=metrics(f[f.method=='selective_agent']);assert s['coverage']==.5 and s['cost_per_100']==250
    assert len(bootstrap(raw,.8,20,42,100,5))==4

def test_repair_only_allowlisted_syntax():
    lines=evidence(record())
    p={'steps':[{'op':'sub','args':['table_1.n0','table_1.n1']},{'op':'/','args':['@0','table_1.n1']}]}
    assert execute(p,lines,True)[0]==.5
    p={'steps':[{'op':'mul','args':['table_1.n0',1000]}]}
    assert execute(p,lines,True)[0]==180000
    p['steps'][0]['args'][1]=1.08
    with pytest.raises(ValueError,match='unsupported_constant'):execute(p,lines,True)

def test_final_answer_requires_evidence_dependency():
    p={'steps':[{'op':'identity','args':['table_1.n0']},{'op':'identity','args':['const:1']}]}
    with pytest.raises(ValueError,match='no_evidence'):execute(p,evidence(record()),True)

def test_compact_evidence_retains_reference_ids_and_raw_units():
    l=Line('table_1','Margin | 12% | (120)')
    r=render([l]);assert '12% [table_1.n0]' in r and '(120) [table_1.n1]' in r
    assert index([l])=={'table_1.n0':[.12],'table_1.n1':[-120.]}


def test_short_reference_program_and_confidence():
    from backend import program_schema
    lines=evidence(record()); a=aliases(lines); inverse={v:k for k,v in a.items()}
    p={'steps':[{'op':'subtract','args':[inverse['table_1.n0'],inverse['table_1.n1']]},{'op':'divide','args':['R0',inverse['table_1.n1']]}]}
    assert execute(p,lines,True)[0]==.5
    schema=program_schema(render(lines,compact=True))
    allowed=schema['properties']['steps']['items']['properties']['args']['items']['enum']
    assert set(a).issubset(allowed) and 'R0' in allowed and '@1.n6' not in allowed
    assert confidence({'confidence':95})==0 and confidence({'confidence':.95})==.95
    assert render(lines,compact=True).count('[')>len(lines)
    with pytest.raises(ValueError,match='forward_reference'):
        execute({'steps':[{'op':'identity','args':['R0']}]},lines,True)

def test_short_reference_conflict_preserved():
    lines=evidence(record())+[Line('table_1','sales | 270 | 120')]
    inverse={v:k for k,v in aliases(lines).items()}
    p={'steps':[{'op':'identity','args':[inverse['table_1.n0']]}]}
    with pytest.raises(ValueError,match='conflicting_evidence'):execute(p,lines,True)
