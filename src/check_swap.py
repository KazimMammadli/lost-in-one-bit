# Independent recomputation and robustness checks for notes/swap-check.md. Run from the project root: python3 -I src/check_swap.py
import json,csv,sys
from statistics import mean
import numpy as np
d=json.load(open('results/swap/langs12/swap.json')); v1=json.load(open('results/swap/feasibility/swap.json'))
print('same tensors as v1',d['tensors']==v1['tensors'],'same text',[d['text_sha256'][l]==v1['text_sha256'][l] for l in v1['text_sha256']])
D={r['lang']:float(r['drop']) for r in csv.DictReader(open('results/langs/qwen35_4b/drops.csv'))}
M=dict(az='azj_Latn',ky='kir_Cyrl',tr='tur_Latn',en='eng_Latn',ka='kat_Geor',et='est_Latn',ru='rus_Cyrl',uz='uzn_Latn',fi='fin_Latn',kk='kaz_Cyrl',de='deu_Latn'); M['is']='isl_Latn'
L=list(M); y=[D[M[l]] for l in L]; p=d['ppl']; tpl=d['tokens_per_line']
def ranks(x):
    return np.array([sum(b<a for b in x)+(sum(b==a for b in x)+1)/2 for a in x])
rho=lambda x,y: float(np.corrcoef(ranks(x),ranks(y))[0,1])
Q=['b0-7','b8-15','b16-23','b24-31']
dm={q:np.array([[a-b for a,b in zip(p['break_'+q][l],p['bf16'][l])] for l in L]) for q in Q}; t=np.array([tpl[l] for l in L])
print('independent rho sentence',{q:round(rho(dm[q].mean(1)*t,y),3) for q in Q}); print('token',{q:round(rho(dm[q].mean(1),y),3) for q in Q})
print('tokens/line alone',round(rho(t,y),3),'bf16 nll',round(rho([mean(p['bf16'][l]) for l in L],y),3))
def partial(x,y,z):
    a,b,c=rho(x,y),rho(x,z),rho(y,z); return (a-b*c)/((1-b*b)*(1-c*c))**.5
for s,n in ((t,'sentence'),(1,'token')):
    e,l=dm['b0-7'].mean(1)*s,dm['b24-31'].mean(1)*s
    print(n,'early|late',round(partial(e,y,l),2),'late|early',round(partial(l,y,e),2),'early|tokens',round(partial(e,y,t),2),'late|tokens',round(partial(l,y,t),2))
    for q in Q:
        x=dm[q].mean(1)*s; print('  LOO',q,round(min(rho(np.delete(x,i),np.delete(y,i)) for i in range(12)),2),end='')
    print()
for h in (slice(0,4),slice(4,8)): print('half',h.start,{q:round(rho(dm[q][:,h].mean(1),y),2) for q in Q})
g=np.random.default_rng(0); B=[]
for _ in range(5000):
    i=g.integers(0,12,12)
    if len(set(i))<5: continue
    yy=np.array(y)[i]; B.append([rho(dm['b0-7'].mean(1)[i]*s,yy)-rho(dm['b24-31'].mean(1)[i]*s,yy) for s in (t[i],1)])
print('early-late rho diff CI (sentence, token)',np.percentile(np.array(B),[2.5,97.5],axis=0).round(2).tolist())
tot=np.array([mean(p['ternary'][l])-mean(p['bf16'][l]) for l in L])
print('share b0-7 / sum of 4',{l:round(float(dm['b0-7'][i].mean()/sum(dm[q][i].mean() for q in Q)),2) for i,l in enumerate(L)})
print('sum of 4 / total',{l:round(float(sum(dm[q][i].mean() for q in Q)/tot[i]),2) for i,l in enumerate(L)})
print('ratio az-ish: high4/low5 mean token',{q:round(float(dm[q].mean(1)[[L.index(k) for k in ('ka','et','is','az')]].mean()/dm[q].mean(1)[[L.index(k) for k in ('ky','tr','de','ru','en')]].mean()),2) for q in Q})
