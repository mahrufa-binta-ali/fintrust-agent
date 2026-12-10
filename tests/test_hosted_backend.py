from backend import Backend

class FakeResponse:
    status_code=200
    headers={}
    def raise_for_status(self): pass
    def json(self): return {'choices':[{'message':{'content':'{"answer": 0.5, "confidence": 0.8, "abstain": false}'},'finish_reason':'stop'}],'usage':{'prompt_tokens':30,'completion_tokens':50,'total_tokens':80}}

def test_groq_reasoning_payload(tmp_path,monkeypatch):
    monkeypatch.setenv('FINTRUST_API_KEY','test-only-key')
    b=Backend('api','openai/gpt-oss-120b','https://api.groq.com/openai/v1',tmp_path)
    calls=[]
    def post(url,json,timeout):
        calls.append(json); return FakeResponse()
    monkeypatch.setattr(b.session,'post',post)
    assert b.ask('direct','What is growth?','Revenue 180, prior 120')['answer']==.5
    assert calls[0]['max_completion_tokens']==4096 and 'max_tokens' not in calls[0]
    assert calls[0]['reasoning_effort']=='medium' and calls[0]['include_reasoning'] is False
    assert b.diagnostics[0]['api_total_tokens']==80
    b.ask('direct','What is growth?','Revenue 180, prior 120')
    assert len(calls)==1 and b.hits==1

def test_groq_rate_limit(tmp_path,monkeypatch):
    monkeypatch.setenv('FINTRUST_API_KEY','test-only-key')
    b=Backend('api','openai/gpt-oss-120b','https://api.groq.com/openai/v1',tmp_path)
    class RateLimited(FakeResponse):
        status_code=429
        headers={'Retry-After':'3'}
    responses=iter([RateLimited(),FakeResponse()]); delays=[]
    monkeypatch.setattr(b.session,'post',lambda *a,**k:next(responses))
    monkeypatch.setattr('backend.time.sleep',delays.append)
    assert b.ask('direct','Question','Evidence')['answer']==.5
    assert delays==[3]
