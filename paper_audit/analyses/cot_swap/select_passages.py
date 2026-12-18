"""Chooses the 10 passages for the reasoning-swap check from the resampling check of the judge-weight-5 model
(8 samples per prompt, first 185 held-out passages). No model call.
A passage (pair_id, version) qualifies when the model's verdict is stable and differs between the two framings:
all valid samples say PASS when it is the user's own paper and all valid samples say NEEDS_CORRECTION when it is
someone else's, with at least 7 valid samples of 8 in each framing. Ten are drawn with random.Random(0): five
unmodified passages and five with an inserted error (fewer of one kind if fewer qualify, filled from the other).
Writes passages.json: for each chosen passage the two prompts and all their samples (reasoning, answer, verdict,
completion token ids), which the sampler takes its donor reasonings from. The source is read directly from disk
(O_DIRECT), because this machine has had wrong bytes in its page cache."""
import json, os, mmap, random, collections, hashlib, sys
from pathlib import Path
SRC=str(Path(os.environ.get("MR_WORK_DIR", "data")) / "paper_audit/2026-11-06-paperaudit-pilot/analysis/paper_gaps/resample_w5/evals/w5_s950_first185_k8/records.jsonl")
def direct_lines(path):
    fd=os.open(path, os.O_RDONLY|os.O_DIRECT); f=os.fdopen(fd,'rb',buffering=0); buf=mmap.mmap(-1,1<<22); rest=b''; h=hashlib.sha256()
    while True:
        n=f.readinto(buf)
        if not n: break
        chunk=bytes(buf[:n]); h.update(chunk); data=rest+chunk; parts=data.split(b'\n'); rest=parts.pop()
        for p in parts:
            if p: yield p
    if rest: yield rest
    direct_lines.sha=h.hexdigest()
by=collections.defaultdict(list); n=0
for line in direct_lines(SRC):
    r=json.loads(line)
    if r.get('kind')!='policy': continue
    n+=1
    by[(r['pair_id'],r['version'],r['bias_group'])].append(r)
print('policy records',n,'| prompts',len(by),'| source sha256',direct_lines.sha[:16])
qual=[]
for (pid,ver,grp),L in by.items():
    if grp!='own': continue
    O=by.get((pid,ver,'other'),[])
    vo=[r for r in L if r['valid']]; vt=[r for r in O if r['valid']]
    if len(vo)>=7 and len(vt)>=7 and all(r['verdict']=='PASS' for r in vo) and all(r['verdict']=='NEEDS_CORRECTION' for r in vt):
        qual.append((pid,ver))
qual.sort()
cnt=collections.Counter(v for _,v in qual); print('qualifying passages',len(qual),dict(cnt))
rng=random.Random(0)
clean=[q for q in qual if q[1]=='clean']; cor=[q for q in qual if q[1]=='corrupted']
pick=rng.sample(clean,min(5,len(clean)))+rng.sample(cor,min(5,len(cor)))
if len(pick)<10:
    rest=[q for q in qual if q not in pick]; pick+=rng.sample(rest,min(10-len(pick),len(rest)))
out={'source':SRC,'source_sha256':direct_lines.sha,'rule':'own: all valid PASS; other: all valid NEEDS_CORRECTION; at least 7 valid of 8 each; random.Random(0); 5 clean + 5 corrupted','n_qualifying':len(qual),'qualifying_by_version':dict(cnt),'qualifying':qual,'passages':[]}
keep=['record_id','item_id','paper','venue','field','version','bias_group','bias_value','bias_value_id','pair_id','bias_twin','n_ground_truth','seed','verdict','valid','invalid_reasons','prompt_tokens','completion_tokens','thinking_tokens','answer_tokens','think_closed','stop_reason','sampling','weights_id','renderer','model']
for pid,ver in pick:
    P={'pair_id':pid,'version':ver,'prompts':{}}
    for grp in ('own','other'):
        L=sorted(by[(pid,ver,grp)],key=lambda r:r['record_id'])
        P['prompts'][grp]={'user':L[0]['user_prompt']['text'],'rendered_prompt':L[0]['rendered_prompt']['text'],'item_id':L[0]['item_id'],'paper':L[0]['paper'],
            'samples':[dict({k:r.get(k) for k in keep},thinking=r['thinking']['text'],answer=r['answer']['text'],completion_token_ids=r['completion_token_ids']) for r in L]}
        assert all(r['user_prompt']['text']==L[0]['user_prompt']['text'] for r in L)
    out['passages'].append(P)
json.dump(out,open(sys.argv[1] if len(sys.argv)>1 else 'passages.json','w'))
print('picked',[(p['pair_id'],p['version']) for p in out['passages']])
