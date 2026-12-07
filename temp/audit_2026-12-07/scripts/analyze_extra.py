import collections
import csv
import json
import math
from pathlib import Path

ROOT=Path('/home/charles/Robotic-Arm-FB-CPR')
def read_rows(path):
    try:
        with open(path, newline='') as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def fnum(x):
 try:
  return float(x)
 except Exception:
  return None
def mean(xs):
 xs=[x for x in xs if x is not None]
 return round(sum(xs)/len(xs),4) if xs else None
def ranks(xs):
 order=sorted(range(len(xs)),key=lambda i:xs[i])
 r=[0.0]*len(xs)
 i=0
 while i<len(order):
  j=i
  while j+1<len(order) and xs[order[j+1]]==xs[order[i]]:
   j+=1
  avg=(i+j)/2+1
  for k in range(i,j+1):
   r[order[k]]=avg
  i=j+1
 return r
def pearson(xs,ys):
 pairs=[(x,y) for x,y in zip(xs,ys,strict=True) if x is not None and y is not None]
 if len(pairs)<3:
  return None
 xs=[p[0] for p in pairs]
 ys=[p[1] for p in pairs]
 mx=sum(xs)/len(xs)
 my=sum(ys)/len(ys)
 den=math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
 if den==0:
  return None
 return round(sum((x-mx)*(y-my) for x,y in pairs)/den,4)
def spearman(rows,xk,yk):
 pairs=[(r[xk],r[yk]) for r in rows if r.get(xk) is not None and r.get(yk) is not None]
 if len(pairs)<3:
  return None
 return pearson(ranks([p[0] for p in pairs]),ranks([p[1] for p in pairs]))
def corr2(rows,xk,yk):
 pairs=[(r[xk],r[yk]) for r in rows if r.get(xk) is not None and r.get(yk) is not None]
 return {'n':len(pairs),'pearson':pearson([p[0] for p in pairs],[p[1] for p in pairs]),'spearman':spearman(rows,xk,yk)}
r5=[]
for r in read_rows(ROOT/'logs/latent_search/r5_cells.csv'):
  for k in ['reward_mean','success','align','task_cost','hold_cost','hold_strict']:
   r[k]=fnum(r.get(k))
  r['family']='fbcpr' if 'fbcpr' in r['ckpt'] else 'fb'
  r5.append(r)
base={}
for r in r5:
 if r['method']=='z_reward':
  base[(r['form'],r['cost'],r['ckpt'],r['task'])]=r
rd=collections.defaultdict(list)
sd=collections.defaultdict(list)
for r in r5:
 if r['method'] not in ('SEARCHED','POP_MEAN','HYBRID'):
  continue
 b=base.get((r['form'],r['cost'],r['ckpt'],r['task']))
 if b is None:
  continue
 for key in [(r['family'],r['form'],r['cost'],r['method']),(r['family'],r['form'],r['method'])]:
  rd[key].append(r['reward_mean']-b['reward_mean'])
  sd[key].append(r['success']-b['success'])
delta_by_family=[{'key':str(k),'n':len(rd[k]),'reward_delta':mean(rd[k]),'success_delta':mean(sd[k])} for k in sorted(rd,key=str)]
zg=collections.defaultdict(list)
for r in r5:
 if r['method']=='z_reward':
  zg[(r['family'],r['ckpt'])].append(r)
zrew_ckpt=[{'key':str(k),'n':len(v),'reward_mean':mean([x['reward_mean'] for x in v]),'success_mean':mean([x['success'] for x in v])} for k,v in sorted(zg.items(),key=lambda kv:str(kv[0]))]
zg2=collections.defaultdict(list)
for r in r5:
 if r['method']=='z_reward':
  zg2[(r['family'],r['task'])].append(r)
zrew_task=[{'key':str(k),'n':len(v),'reward_mean':mean([x['reward_mean'] for x in v]),'success_mean':mean([x['success'] for x in v])} for k,v in sorted(zg2.items(),key=lambda kv:str(kv[0]))]
allrows=[]
lat=ROOT/'logs/latent_search'
for p in sorted(lat.rglob('eval.csv')):
 parts=p.relative_to(lat).parts
 if 'smoke' in parts[0] or 'tmp' in parts or parts[0].startswith('superseded'):
  continue
 if len(parts)<4:
  continue
 phase=parts[0]
 ckpt=parts[1]
 task=parts[2]
 fam='fbcpr' if 'fbcpr' in ckpt else 'fb'
 for r in read_rows(p):
   rew=fnum(r.get('reward_mean'))
   suc=fnum(r.get('success_rate'))
   if rew is None or suc is None:
    continue
   allrows.append({'phase':phase,'ckpt':ckpt,'task':task,'family':fam,'method':r.get('z'),'reward':rew,'success':suc,'align':fnum(r.get('align_cost')),'file':str(p.relative_to(ROOT))})
pre=[r for r in allrows if not r['phase'].startswith('r5')]
phase_counts={ph:len([r for r in allrows if r['phase']==ph]) for ph in sorted({r['phase'] for r in allrows})}
corr_by_phase={}
for ph in sorted({r['phase'] for r in pre}):
 sel=[r for r in pre if r['phase']==ph]
 if len(sel)>=20:
  corr_by_phase[ph]={'reward_success':corr2(sel,'reward','success'),'align_reward':corr2(sel,'align','reward'),'align_success':corr2(sel,'align','success'),'tasks':sorted({r['task'] for r in sel})}
single_phases=['search_es','search_random','v2_single','v3_single','v4_single']
rew_rows=[r for r in allrows if r['phase'] in single_phases and r['method'] in ('reward','single_reward')]
rg=collections.defaultdict(list)
for r in rew_rows:
 rg[(r['phase'],r['family'])].append(r)
 rg[(r['phase'],r['ckpt'])].append(r)
rew_by=[{'key':str(k),'n':len(v),'reward_mean':mean([x['reward'] for x in v]),'success_mean':mean([x['success'] for x in v])} for k,v in sorted(rg.items(),key=lambda kv:str(kv[0]))]
groups=collections.defaultdict(list)
for r in pre:
 groups[(r['phase'],r['ckpt'],r['task'])].append(r)
pos=neg=zeron=0
examples=[]
for k,v in groups.items():
 if len(v)>=4:
  c=pearson([r['reward'] for r in v],[r['success'] for r in v])
  if c is None:
   continue
  if c>0.05:
   pos+=1
  elif c<-0.05:
   neg+=1
  else:
   zeron+=1
  examples.append({'cell':str(k),'n':len(v),'pearson':c})
within={'pos':pos,'neg':neg,'near_zero':zeron,'groups_ge4':len(examples),'examples_sorted':sorted(examples,key=lambda d:d['pearson'])}
top50=sorted(pre,key=lambda r:r['reward'],reverse=True)[:50]
top50_info={'n':len(top50),'mean_success':mean([r['success'] for r in top50]),'mean_reward':mean([r['reward'] for r in top50]),'rows':[{'reward':r['reward'],'success':r['success'],'align':r['align'],'phase':r['phase'],'ckpt':r['ckpt'],'task':r['task'],'method':r['method']} for r in top50[:15]]}
edges=[0,0.02,0.05,0.1,0.2,0.4,1.01]
align_bins=[]
for lo,hi in zip(edges[:-1],edges[1:],strict=True):
 sel=[r for r in pre if r['align'] is not None and lo<=r['align']<hi]
 align_bins.append({'bin':str(lo)+'..'+str(hi),'n':len(sel),'mean_reward':mean([r['reward'] for r in sel]),'mean_success':mean([r['success'] for r in sel])})
result={'r5_rows':len(r5),'all_eval_rows':len(allrows),'pre_r5_rows':len(pre),'phase_counts':phase_counts,'corr_by_phase_pre':corr_by_phase,'reward_method_single_phases':rew_by,'within_cell_pre':within,'top50_pre':top50_info,'align_bins_pre':align_bins,'r5_delta_by_family':delta_by_family,'r5_zreward_by_ckpt':zrew_ckpt,'r5_zreward_by_family_task':zrew_task}
out=ROOT/'temp/audit_2026-12-07/results/extra_analysis.json'
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(result,indent=2))
print('WROTE',out)
print('COUNTS r5',len(r5),'all',len(allrows),'pre',len(pre))
print('PHASE_COUNTS',phase_counts)
print('CORR_BY_PHASE_PRE')
for k in sorted(corr_by_phase):
 print(k,corr_by_phase[k]['reward_success'],corr_by_phase[k]['align_reward'])
print('REWARD_METHOD_BY_PHASE_FAMILY_CKPT')
for d in rew_by:
 print(d)
print('WITHIN_CELL_PRE pos neg zero groups',pos,neg,zeron,len(examples))
print('WORST_WITHIN',sorted(examples,key=lambda d:d['pearson'])[:8])
print('BEST_WITHIN',sorted(examples,key=lambda d:d['pearson'])[-5:])
print('TOP50_PRE',top50_info['mean_success'],top50_info['mean_reward'])
for d in top50_info['rows']:
 print(d)
print('ALIGN_BINS_PRE',align_bins)
print('R5_DELTA_BY_FAMILY')
for d in delta_by_family:
 print(d)
print('R5_ZREWARD_BY_CKPT')
for d in zrew_ckpt:
 print(d)
print('R5_ZREWARD_BY_FAMILY_TASK')
for d in zrew_task:
 print(d)
