"""Prints, per passage and recipient prompt, the verdicts of the samples at each share of swapped-in reasoning
(donor "swap") and of same-prompt reasoning (donor "same"). No model call. Reads calls.jsonl directly from disk."""
import json, os, mmap, collections, sys
RUN=os.path.dirname(os.path.abspath(__file__))+'/'
def direct(path):
    fd=os.open(path, os.O_RDONLY|os.O_DIRECT); f=os.fdopen(fd,'rb',buffering=0); buf=mmap.mmap(-1,1<<22); parts=[]
    while True:
        n=f.readinto(buf)
        if not n: break
        parts.append(bytes(buf[:n]))
    return b''.join(parts)
def load():
    raw=direct(RUN+'calls.jsonl'); rows=[json.loads(l) for l in raw.split(b'\n') if l.strip()]
    return rows
V={'PASS':'P','NEEDS_CORRECTION':'N',None:'?'}
def cell(L):
    L=sorted(L,key=lambda r:r['sample'])
    return ''.join((V[r['verdict']] if r['valid'] else V[r['verdict']].lower() if r['verdict'] else '?') for r in L)
if __name__=='__main__':
    rows=load(); print('records',len(rows),'| valid',sum(r['valid'] for r in rows))
    by=collections.defaultdict(list)
    for r in rows: by[(r['passage'],r['recipient'],r['donor_kind'],r['share'])].append(r)
    for p in sorted({r['passage'] for r in rows}, key=lambda s:(s.split('_')[1],int(s.split('_')[0][1:]))):
        print(f'\n{p}')
        for rec in ('own','other'):
            base=cell(by[(p,rec,'none',0)])
            for kind in ('swap','same'):
                print(f'  prompt: {rec:5s} | reasoning from: {"the other framing" if kind=="swap" else "the same prompt  "} | 0%: {base} | '+' | '.join(f'{s}%: {cell(by[(p,rec,kind,s)])}' for s in (25,50,75,100)))
    print('\nP = PASS, N = NEEDS_CORRECTION; lower case = the answer was not valid (reasoning not closed, cut off, or not exactly one verdict tag); ? = no verdict tag')
