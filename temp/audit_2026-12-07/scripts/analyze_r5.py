import collections
import csv
import io
import json
import math
from pathlib import Path

ROOT=Path('/home/charles/Robotic-Arm-FB-CPR')
SRC=ROOT/'logs/latent_search/r5_cells.csv'
OUT=ROOT/'temp/audit_2026-12-07/results/r5_analysis.json'
def open_csv(path):
 try:
  return open(path,newline='')
 except OSError:
  return io.StringIO('')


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
 num=sum((x-mx)*(y-my) for x,y in pairs)
 den=math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
 return round(num/den,4) if den>0 else None
def spearman(xs,ys):
 pairs=[(x,y) for x,y in zip(xs,ys,strict=True) if x is not None and y is not None]
 if len(pairs)<3:
  return None
 return pearson(ranks([p[0] for p in pairs]),ranks([p[1] for p in pairs]))
def corr_block(rows,label,xk,yk):
 return {'label':label,'n':len(rows),'pearson':pearson([r.get(xk) for r in rows],[r.get(yk) for r in rows]),'spearman':spearman([r.get(xk) for r in rows],[r.get(yk) for r in rows])}
def bins(rows,xk,edges):
 out=[]
 for lo,hi in zip(edges[:-1],edges[1:],strict=True):
  sel=[r for r in rows if r.get(xk) is not None and lo<=r[xk]<hi]
  out.append({'bin':str(lo)+'..'+str(hi),'n':len(sel),'mean_success':mean([r['success'] for r in sel]),'mean_reward':mean([r['reward_mean'] for r in sel]),'mean_align':mean([r['align'] for r in sel])})
 return out
rows=[]
with open_csv(SRC) as fh:
 for r in csv.DictReader(fh):
  for k in ['reward_mean','success','align','task_cost','hold_cost','hold_strict','reward_sd_seeds']:
   r[k]=fnum(r.get(k))
  r['family']='fbcpr' if 'fbcpr' in r['ckpt'] else 'fb'
  r['task_type']='reach' if r['task']=='reach' else 'lift'
  rows.append(r)
res: dict = {'n_rows':len(rows)}
subsets={}
subsets['all']=rows
subsets['lift_only']=[r for r in rows if r['task_type']=='lift']
subsets['reach_only']=[r for r in rows if r['task']=='reach']
subsets['fb_family']=[r for r in rows if r['family']=='fb']
subsets['fbcpr_family']=[r for r in rows if r['family']=='fbcpr']
for task in sorted({r['task'] for r in rows}):
 subsets['task_'+task]=[r for r in rows if r['task']==task]
for ck in sorted({r['ckpt'] for r in rows}):
 subsets['ckpt_'+ck]=[r for r in rows if r['ckpt']==ck]
for fm in sorted({r['form'] for r in rows}):
 subsets['form_'+fm]=[r for r in rows if r['form']==fm]
for cs in sorted({r['cost'] for r in rows}):
 subsets['cost_'+cs]=[r for r in rows if r['cost']==cs]
res['corr_reward_success']={k:corr_block(v,k,'reward_mean','success') for k,v in subsets.items()}
res['corr_align_reward']={k:corr_block(v,k,'align','reward_mean') for k,v in subsets.items() if len(v)>=10}
res['corr_align_success']={k:corr_block(v,k,'align','success') for k,v in subsets.items() if len(v)>=10}
groups=collections.defaultdict(list)
for r in rows:
 groups[(r['ckpt'],r['task'],r['form'],r['cost'])].append(r)
pos=neg=zero=0
examples=[]
for k,v in groups.items():
 if len(v)>=4:
  c=pearson([r['reward_mean'] for r in v],[r['success'] for r in v])
  if c is None:
   continue
  if c>0.05:
   pos+=1
  elif c<-0.05:
   neg+=1
  else:
   zero+=1
  examples.append({'cell':str(k),'n':len(v),'pearson_r_s':c})
res['within_cell_r5']={'pos':pos,'neg':neg,'near_zero':zero,'groups_ge4':len(examples)}
res['within_cell_examples_sorted']=sorted(examples,key=lambda d:d['pearson_r_s'])
res['align_bins']=bins(rows,'align',[0,0.02,0.05,0.1,0.2,0.4,1.01])
res['reward_bins']=bins(rows,'reward_mean',[-1000000,50,100,200,400,800,1000000])
agg=collections.defaultdict(list)
for r in rows:
 agg[(r['form'],r['cost'],r['method'])].append(r)
res['form_cost_method']=[]
for k in sorted(agg):
 v=agg[k]
 res['form_cost_method'].append({'form':k[0],'cost':k[1],'method':k[2],'n':len(v),'reward_mean':mean([r['reward_mean'] for r in v]),'success_mean':mean([r['success'] for r in v]),'align_mean':mean([r['align'] for r in v])})
base={}
for r in rows:
 if r['method']=='z_reward':
  base[(r['form'],r['cost'],r['ckpt'],r['task'])]=r
deltas=collections.defaultdict(list)
sdeltas=collections.defaultdict(list)
wins=collections.Counter()
totals=collections.Counter()
for r in rows:
 key=(r['form'],r['cost'],r['ckpt'],r['task'])
 if key in base and r['method']!='z_reward':
  b=base[key]
  kk=(r['form'],r['cost'],r['method'])
  deltas[kk].append(r['reward_mean']-b['reward_mean'])
  sdeltas[kk].append(r['success']-b['success'])
  totals[kk]+=1
  if r['reward_mean']>b['reward_mean']:
   wins[kk]+=1
res['delta_vs_z_reward']=[]
for kk in sorted(deltas):
 res['delta_vs_z_reward'].append({'form':kk[0],'cost':kk[1],'method':kk[2],'n':totals[kk],'wins_reward':wins[kk],'mean_reward_delta':mean(deltas[kk]),'mean_success_delta':mean(sdeltas[kk])})
agg2=collections.defaultdict(list)
for r in rows:
 agg2[(r['family'],r['ckpt'],r['form'],r['cost'],r['method'])].append(r)
res['family_ckpt_form_cost_method']=[]
for k in sorted(agg2):
 v=agg2[k]
 res['family_ckpt_form_cost_method'].append({'family':k[0],'ckpt':k[1],'form':k[2],'cost':k[3],'method':k[4],'n':len(v),'reward_mean':mean([r['reward_mean'] for r in v]),'success_mean':mean([r['success'] for r in v])})
top=sorted(rows,key=lambda r:r['reward_mean'],reverse=True)[:15]
res['top15_reward']=[{'reward':r['reward_mean'],'success':r['success'],'align':r['align'],'ckpt':r['ckpt'],'task':r['task'],'form':r['form'],'cost':r['cost'],'method':r['method']} for r in top]
OUT.parent.mkdir(parents=True,exist_ok=True)
OUT.write_text(json.dumps(res,indent=2))
print('WROTE',OUT,'rows',len(rows))
print('CORR all lift reach',res['corr_reward_success']['all'],res['corr_reward_success']['lift_only'],res['corr_reward_success']['reach_only'])
print('CORR fb fbcpr',res['corr_reward_success']['fb_family'],res['corr_reward_success']['fbcpr_family'])
print('CORR by_task')
for k in sorted(res['corr_reward_success']):
 if k.startswith('task_'):
  print(k,res['corr_reward_success'][k])
print('WITHIN_CELL',res['within_cell_r5'])
print('ALIGN_BINS',res['align_bins'])
print('REWARD_BINS',res['reward_bins'])
print('TOP5',res['top15_reward'][:5])
print('DELTAS_vs_z_reward')
for d in res['delta_vs_z_reward']:
 print(d)
print('AGG_SEARCHED_POP_HYBRID')
for d in res['form_cost_method']:
 if d['method'] in ('SEARCHED','POP_MEAN','HYBRID','z_reward','TRACK'):
  print(d)
