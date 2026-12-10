"""Evidence indexing, controlled perturbations and bounded numerical execution."""
from dataclasses import dataclass
import math, re, random

# FinQA-style numerical notation; parenthesized numbers are treated as negatives.
NUM = re.compile(r'(?<![\w.])(?:\(\s*[-+]?\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*%?\s*\)|[-+]?\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*%?)(?![\w]|\.\d)')
REF = re.compile(r'^(?:text|table)_\d+\.n\d+$')
CONSTANTS = {0, 1, 2, 4, 12, 100, 1000, 1000000, 1000000000, -1}
VARIANTS = ('clean','distractor_removed','support_removed','support_conflict','support_changed')

@dataclass(frozen=True)
class Line:
    key: str
    text: str

def number(s):
    if isinstance(s,bool) or s is None: raise ValueError('Not a number')
    if isinstance(s,(int,float)): v=float(s)
    else:
        t=str(s).strip().replace(',','').replace('$','').replace(' ','')
        neg=t.startswith('(') and t.endswith(')')
        if neg: t=t[1:-1]
        percent=t.endswith('%')
        if percent: t=t[:-1]
        v=float(t)*(-1 if neg else 1)/(100 if percent else 1)
    if not math.isfinite(v) or abs(v)>1e30: raise ValueError('Nonfinite or out of bounds')
    return v

def same(a,b):
    return a is not None and b is not None and math.isclose(a,b,rel_tol=1e-4,abs_tol=1e-4)

def tokenize(line):
    out=[]
    for m in NUM.finditer(line.text):
        try: v=number(m.group())
        except ValueError: continue
        out.append((f'{line.key}.n{len(out)}',v,m))
    return out

def evidence(record):
    # FinQA text_i indices refer to the concatenated pre/post text; table_i to row i.
    texts=record.get('pre_text',[])+record.get('post_text',[])
    lines=[Line(f'text_{i}',str(t)) for i,t in enumerate(texts)]
    lines += [Line(f'table_{i}',' | '.join(map(str,row))) for i,row in enumerate(record.get('table',[]))]
    return lines

def eligible(record):
    try:
        number(record['qa']['exe_ans']); lines=evidence(record); gold=set(record['qa']['gold_inds'])
        supported=[l for l in lines if l.key in gold and l.key!='table_0' and tokenize(l)]
        distractors=[l for l in lines if l.key not in gold and l.key!='table_0' and tokenize(l)]
        return bool(supported and distractors and record['qa']['question'] and gold.issubset({l.key for l in lines}))
    except (ValueError,TypeError,KeyError,AttributeError): return False

def mutate(line,rng):
    # Avoid obvious year tokens when possible, but don't pretend all selected numbers are necessary operands.
    candidates=tokenize(line)
    nonyears=[t for t in candidates if not (t[1].is_integer() and 1900<=t[1]<=2100)]
    _,v,m=rng.choice(nonyears or candidates)
    new=v*1.5 if v else 1.0
    original=m.group(); pct='%' in original
    changed=f'{new*100 if pct else new:.10g}'+('%' if pct else '')
    # Keep the sign/percentage semantics; formatting can change as part of the stress test.
    changed=original[:len(original)-len(original.lstrip())]+changed+original[len(original.rstrip()):]
    return Line(line.key,line.text[:m.start()]+changed+line.text[m.end():])

def variants(record,seed):
    lines=evidence(record); gold=set(record['qa']['gold_inds']); rng=random.Random(seed)
    supporting=[l for l in lines if l.key in gold and l.key!='table_0' and tokenize(l)]
    distractors=[l for l in lines if l.key not in gold and l.key!='table_0' and tokenize(l)]
    target=rng.choice(supporting); changed=mutate(target,rng)
    # Match the number of removed lines (one); not necessarily their token length.
    other=min(distractors,key=lambda l:abs(len(l.text)-len(target.text)))
    return {'clean':lines,'distractor_removed':[l for l in lines if l.key!=other.key],
            'support_removed':[l for l in lines if l.key!=target.key],
            'support_conflict':lines+[changed],
            'support_changed':[changed if l.key==target.key else l for l in lines]}

def index(lines):
    values={}
    for l in lines:
        for ref,v,_ in tokenize(l): values.setdefault(ref,[]).append(v)
    return values

def aliases(lines):
    return {f"N{i:03d}": ref for i,ref in enumerate(index(lines))}

def render(lines, compact=False):
    # Keep all original text and table headers. Annotate each numeric token inline
    # instead of duplicating a full reference list. The value retains its original notation.
    rendered=[]
    reverse={ref:alias for alias,ref in aliases(lines).items()} if compact else {}
    for l in lines:
        text=l.text
        for ref,_,match in reversed(tokenize(l)):
            text=text[:match.end()]+f' [{reverse.get(ref,ref)}]'+text[match.end():]
        rendered.append(f'[{l.key}] {text}')
    return '\n'.join(rendered)

def direct_answer(obj):
    try:
        if not isinstance(obj,dict) or obj.get('abstain') is True: return None
        return number(obj['answer'])
    except (ValueError,TypeError,KeyError): return None

def confidence(obj):
    try:
        v=float(obj.get('confidence',0))
        return v if math.isfinite(v) and 0<=v<=1 else 0
    except (ValueError,TypeError,AttributeError): return 0

def execute(obj,lines,strict=False):
    """Execute a small allowlisted DSL; no eval, arbitrary code, or external tool invocation."""
    if not isinstance(obj,dict) or obj.get('abstain') is True: raise ValueError('abstain')
    steps=obj.get('steps'); values=index(lines); alias=aliases(lines); results=[]; used=set(); dependencies=[]; current_refs=set()
    if not isinstance(steps,list) or not 1<=len(steps)<=12: raise ValueError('invalid_steps')
    def operand(arg):
        if isinstance(arg,(int,float)) and not isinstance(arg,bool):
            if arg not in CONSTANTS: raise ValueError('unsupported_constant')
            arg=f'const:{arg}'
        if not isinstance(arg,str): raise ValueError('operand_not_string')
        if arg in alias: arg=alias[arg]
        if re.fullmatch(r'R\d{1,2}',arg): arg='@'+arg[1:]
        if arg.startswith('@'):
            if not re.fullmatch(r'@\d{1,2}',arg): raise ValueError('bad_step_reference')
            i=int(arg[1:]);
            if i>=len(results): raise ValueError('forward_reference')
            current_refs.update(dependencies[i]); return results[i]
        if arg.startswith('const:'):
            n=number(arg[6:]);
            if n not in CONSTANTS: raise ValueError('unsupported_constant')
            return n
        if not REF.fullmatch(arg) or arg not in values: raise ValueError('unknown_evidence_reference')
        v=values[arg]; used.add(arg); current_refs.add(arg)
        if strict and any(not same(z,v[0]) for z in v[1:]): raise ValueError('conflicting_evidence')
        return v[0]
    for step in steps:
        if not isinstance(step,dict) or not isinstance(step.get('args'),list): raise ValueError('invalid_step')
        op=step.get('op'); args=step['args']
        if not isinstance(op,str): raise ValueError('invalid_operation')
        op={'+':'add','-':'subtract','*':'multiply','/':'divide','mul':'multiply','div':'divide','sub':'subtract','avg':'mean'}.get(op,op)
        if not 1<=len(args)<=64: raise ValueError('invalid_arity')
        current_refs=set(); a=[operand(x) for x in args]
        if op=='identity' and len(a)==1: v=a[0]
        elif op=='sum': v=sum(a)
        elif op=='mean': v=sum(a)/len(a)
        elif op=='min': v=min(a)
        elif op=='max': v=max(a)
        elif len(a)==2:
            p,q=a
            if op=='add': v=p+q
            elif op=='subtract': v=p-q
            elif op=='multiply': v=p*q
            elif op=='divide' and q!=0: v=p/q
            elif op=='power' and abs(q)<=12 and not (p<0 and not q.is_integer()) and not (p==0 and q<0): v=p**q
            else: raise ValueError('invalid_operation')
        else: raise ValueError('invalid_operation')
        results.append(number(v)); dependencies.append(set(current_refs))
    if not dependencies[-1]: raise ValueError('no_evidence')
    # All executed operands are auditable; an operand can still be semantically inappropriate.
    return results[-1],sorted(used)

def evaluate_outputs(direct,program,lines):
    d=direct_answer(direct); pc=confidence(program); dc=confidence(direct)
    reason='ok'; used=[]; tool=None; verified=None
    try:
        tool,used=execute(program,lines,strict=False)
        checked,_=execute(program,lines,strict=True)
        if d is None: reason='direct_unavailable'
        elif not same(d,checked): reason='crosscheck_disagreement'
        else: verified=checked
    except (ValueError,TypeError,OverflowError,ZeroDivisionError) as exc: reason=str(exc)
    return {'direct':d,'calculator':tool,'verified':verified,'score':min(pc,dc) if verified is not None else 0,
            'reason':reason,'refs':used}
