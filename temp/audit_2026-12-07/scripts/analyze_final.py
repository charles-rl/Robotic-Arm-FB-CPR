import csv, json, math, collections
from pathlib import Path
ROOT=Path('/home/charles/Robotic-Arm-FB-CPR')
SRC=ROOT/'logs/latent_search/r5_cells.csv'
OUT=ROOT/'temp/audit_2026-12-07/results/final_analysis.json'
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
 pairs=[(x,y) for x,y in zip(xs,ys) if x is not None and y is not None]
 if len(pairs)<3:
  return None
 xs=[p[0] for p in pairs]
 ys=[p[1] for p in pairs]
 mx=sum(xs)/len(xs)
 my=sum(ys)/len(ys)
 den=math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
 return round(sum((x-mx)*(y-my) for x,y in pairs)/den,4) if den>0 else None
def spearman(xs,ys):
 pairs=[(x,y) for x,y in zip(xs,ys) if x is not None and y is not None]
 if len(pairs)<3:
  return None
 return pearson(ranks([p[0] for p in pairs]),ranks([p[1] for p in pairs]))
rows=[]
with open(SRC,newline='') as fh:
 for r in csv.DictReader(fh):
  for k in ['reward_mean','success','align','reward_sd_seeds','seed_runs']:
   r[k]=fnum(r.get(k))
  r['family']='fbcpr' if 'fbcpr' in r['ckpt'] else 'fb'
  r['stage']='best' if r['ckpt'].endswith('best') else 'latest'
  r['ttype']='reach' if r['task']=='reach' else 'lift'
  rows.append(r)
res: dict = {'n':len(rows)}
groups=collections.defaultdict(list)
for r in rows:
 groups[(r['ckpt'],r['task'],r['form'],r['cost'])].append(r)
resid=[]
for v in groups.values():
 mr=mean([x['reward_mean'] for x in v])
 ms=mean([x['success'] for x in v])
 for x in v:
  resid.append((x['reward_mean']-mr,x['success']-ms,x['ttype']))
def corr_of(pairs):
 return {'n':len(pairs),'pearson':pearson([p[0] for p in pairs],[p[1] for p in pairs]),'spearman':spearman([p[0] for p in pairs],[p[1] for p in pairs])}
res['corr_pooled_r_s']=corr_of([(r['reward_mean'],r['success']) for r in rows])
res['corr_pooled_lift']=corr_of([(r['reward_mean'],r['success']) for r in rows if r['ttype']=='lift'])
res['corr_pooled_reach']=corr_of([(r['reward_mean'],r['success']) for r in rows if r['ttype']=='reach'])
res['corr_within_cell_demeaned']=corr_of([(a,b) for a,b,c in resid])
res['corr_within_lift']=corr_of([(a,b) for a,b,c in resid if c=='lift'])
res['corr_within_reach']=corr_of([(a,b) for a,b,c in resid if c=='reach'])
cell_means=[(mean([x['reward_mean'] for x in v]),mean([x['success'] for x in v])) for v in groups.values() if len(v)>=4]
res['corr_between_cell_means']=corr_of(cell_means)
def bins(sub,edges):
 out=[]
 for lo,hi in zip(edges[:-1],edges[1:]):
  sel=[r for r in sub if r['reward_mean'] is not None and lo<=r['reward_mean']<hi]
  out.append({'bin':str(lo)+'..'+str(hi),'n':len(sel),'mean_success':mean([r['success'] for r in sel]),'mean_reward':mean([r['reward_mean'] for r in sel])})
 return out
res['bins_lift_reward']=bins([r for r in rows if r['ttype']=='lift'],[-1000000,50,100,200,400,800,1000000])
res['bins_reach_reward']=bins([r for r in rows if r['ttype']=='reach'],[-1000000,20,30,40,50,1000000])
zr={}
for r in rows:
 if r['method']=='z_reward':
  zr[(r['ckpt'],r['task'])]=r
pairs=[]
for stage in ['best','latest']:
 for task in sorted(set(r['task'] for r in rows)):
  a=zr.get(('ckpt_v3__fb_'+stage,task))
  b=zr.get(('ckpt_v3__fbcpr_'+stage,task))
  if a and b:
   pairs.append({'stage':stage,'task':task,'fb_reward':a['reward_mean'],'fbcpr_reward':b['reward_mean'],'reward_delta':round(b['reward_mean']-a['reward_mean'],2),'fb_success':a['success'],'fbcpr_success':b['success'],'success_delta':round(b['success']-a['success'],4)})
res['fb_vs_fbcpr_zreward_pairs']=pairs
def agg_pairs(sel):
 return {'n':len(sel),'mean_reward_delta_fbcpr_minus_fb':mean([p['reward_delta'] for p in sel]),'mean_success_delta':mean([p['success_delta'] for p in sel]),'reward_wins_fbcpr':sum(1 for p in sel if p['reward_delta']>0),'success_wins_fbcpr':sum(1 for p in sel if p['success_delta']>0),'success_ties':sum(1 for p in sel if p['success_delta']==0)}
res['fb_vs_fbcpr_agg']={'all':agg_pairs(pairs),'lift':agg_pairs([p for p in pairs if p['task']!='reach']),'lift_excl_far_right':agg_pairs([p for p in pairs if p['task'] not in ('reach','lift_far_right')]),'reach_only':agg_pairs([p for p in pairs if p['task']=='reach']),'excl_far_right_all':agg_pairs([p for p in pairs if p['task']!='lift_far_right'])}
fam=collections.defaultdict(list)
for r in rows:
 fam[(r['family'],r['task'])].append(r)
res['family_task_means_allrows']=[{'family':k[0],'task':k[1],'n':len(v),'reward':mean([x['reward_mean'] for x in v]),'success':mean([x['success'] for x in v])} for k,v in sorted(fam.items())]
idx={}
for r in rows:
 if r['method']=='SEARCHED':
  idx[(r['form'],r['cost'],r['ckpt'],r['task'])]=r
costpairs=[]
ckpts=sorted(set(r['ckpt'] for r in rows))
tasks=sorted(set(r['task'] for r in rows))
for form in ['single','seq']:
 for ca,cb in [('reward','align'),('hold','align'),('hold','reward')]:
  rd=[]
  sd=[]
  wr=0
  ws=0
  for ck in ckpts:
   for task in tasks:
    a=idx.get((form,ca,ck,task))
    b=idx.get((form,cb,ck,task))
    if a and b:
     rd.append(a['reward_mean']-b['reward_mean'])
     sd.append(a['success']-b['success'])
     wr+=1 if a['reward_mean']>b['reward_mean'] else 0
     ws+=1 if a['success']>b['success'] else 0
  costpairs.append({'form':form,'a':ca,'b':cb,'n':len(rd),'reward_delta':mean(rd),'success_delta':mean(sd),'reward_wins_a':wr,'success_wins_a':ws})
res['cost_paired_searched']=costpairs
seedagg=collections.defaultdict(list)
for r in rows:
 if r['method']=='SEARCHED' and r['reward_sd_seeds'] is not None:
  seedagg[(r['form'],r['cost'])].append(r['reward_sd_seeds'])
res['searched_seed_sd']=[{'form':k[0],'cost':k[1],'n':len(v),'mean_sd':mean(v),'max_sd':max(v) if v else None} for k,v in sorted(seedagg.items())]
res['seed_runs_counter']={str(k):v for k,v in sorted(collections.Counter((r['form'],r['cost'],r['seed_runs']) for r in rows).items(),key=lambda kv:str(kv[0]))}
top=sorted(rows,key=lambda r:r['reward_mean'],reverse=True)[:20]
res['top20_reward']=[{'reward':r['reward_mean'],'success':r['success'],'ckpt':r['ckpt'],'task':r['task'],'form':r['form'],'cost':r['cost'],'method':r['method']} for r in top]
res['top20_mean_success']=mean([r['success'] for r in top])
tops=sorted(rows,key=lambda r:r['success'],reverse=True)[:20]
res['top20_success']=[{'reward':r['reward_mean'],'success':r['success'],'ckpt':r['ckpt'],'task':r['task'],'form':r['form'],'cost':r['cost'],'method':r['method']} for r in tops]
res['top20_success_mean_reward']=mean([r['reward_mean'] for r in tops])
OUT.write_text(json.dumps(res,indent=2))
print('WROTE',OUT)
keys=['corr_pooled_r_s','corr_pooled_lift','corr_pooled_reach','corr_within_cell_demeaned','corr_within_lift','corr_within_reach','corr_between_cell_means','fb_vs_fbcpr_agg','cost_paired_searched','searched_seed_sd','seed_runs_counter','top20_mean_success','top20_success_mean_reward']
print(json.dumps({k:res[k] for k in keys},indent=2))
for p in pairs:
 print(p)
print('BINS_LIFT',res['bins_lift_reward'])
print('BINS_REACH',res['bins_reach_reward'])
