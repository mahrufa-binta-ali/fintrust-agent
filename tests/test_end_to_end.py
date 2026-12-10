import json, sys
import pandas as pd
import run

def make_record(i):
    return {'id':f'company{i}/2020/page.pdf-1','pre_text':['Other expenses were 40.'],'post_text':['More data 15.'],'table':[['metric','2021','2020'],['sales','180','120']], 'qa':{'question':'What was sales growth?','exe_ans':.5,'gold_inds':{'table_1':'sales'}}}

class FakeBackend:
    def __init__(self,*args,**kwargs):self.calls=0;self.hits=0
    def ask(self,kind,question,context):
        self.calls+=1
        if kind=='direct':return {'answer':.5,'confidence':.9}
        return {'steps':[{'op':'subtract','args':['table_1.n0','table_1.n1']},{'op':'divide','args':['@0','table_1.n1']}],'confidence':.9}

def test_end_to_end_mock(tmp_path,monkeypatch):
    d=tmp_path/'data';d.mkdir()
    for split,ids in [('dev',[1,2]),('test',[3,4])]: (d/f'{split}.json').write_text(json.dumps([make_record(i) for i in ids]))
    o=tmp_path/'out'; monkeypatch.setattr(run,'Backend',FakeBackend);monkeypatch.setattr(sys,'argv',['run.py','--data',str(d),'--out',str(o),'--dev-n','2','--test-n','2','--bootstrap','10']);run.main()
    m=pd.read_csv(o/'metrics.csv');assert len(m)==24;assert (m[m.variant=='all'].n==10).all();assert len(list(o.glob('*.png')))==5;assert (o/'risk_coverage.svg').exists();assert 'N/A' in (o/'risk_coverage.svg').read_text(encoding='utf-8');assert (o/'SUMMARY.md').exists();assert 'risk_coverage.svg' in (o/'SUMMARY.md').read_text(encoding='utf-8')
    assert json.loads((o/'manifest.json').read_text())['new_model_calls']==40

def test_clean_only_mock(tmp_path,monkeypatch):
    d=tmp_path/'data';d.mkdir()
    for split,ids in [('dev',[1,2]),('test',[3,4])]: (d/f'{split}.json').write_text(json.dumps([make_record(i) for i in ids]))
    o=tmp_path/'out';monkeypatch.setattr(run,'Backend',FakeBackend);monkeypatch.setattr(sys,'argv',['run.py','--data',str(d),'--out',str(o),'--dev-n','2','--test-n','2','--bootstrap','10','--clean-only']);run.main()
    manifest=json.loads((o/'manifest.json').read_text());assert manifest['new_model_calls']==8 and manifest['variants']==['clean']
    assert len(pd.read_csv(o/'metrics.csv'))==8
