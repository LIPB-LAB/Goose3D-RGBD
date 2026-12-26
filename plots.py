"""python 04_Code/plots.py 03_Data [output_dir]  # after analysis.py"""
import csv,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
D=Path(sys.argv[1])
O=Path(sys.argv[2]) if len(sys.argv)>2 else Path('.')
O.mkdir(exist_ok=True,parents=True)
def rows(f):
 with (D/f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
G=defaultdict(list)
for r in rows('Weight/capture_predictions.csv'):G[r['Goose_ID']].append(r)
ids=np.array(sorted(G));A=[G[i] for i in ids]
def field(k):return np.array([g[0][k] for g in A])
Y=field('Weight_kg').astype(float)
dev=field('Split_Role')=='Development';hold=~dev;cont=field('Cohort_Tier')=='Primary_Continuous'
gate=np.array([len(g)>=2 and np.mean([float(t['Fill_Fraction']) for t in g])<.35 for g in A])
mods=['Raw_Cloud_147D','RGB_Only_Frozen','Vol_1D_Huber','Vol_SA_2D_Huber','Geom3D_104D','Geom3D_Plus_RGB']
P=np.array([[np.median([float(t['Pred_'+m+'_kg']) for t in g]) for g in A] for m in mods])
err=P-Y;ape=abs(err)/Y*100
worst=np.flatnonzero(hold)[np.argsort(-ape[-1,hold])[:2]]
print('Two highest holdout APEs',ids[worst],ape[-1,worst],err[-1,worst])
ink='#173551';blue='#2468a4';red='#be4325';teal='#007668';gold='#aa5705';grey='#607990';purple='#71789b'
plt.rcParams.update({'font.size':8,'axes.edgecolor':'#98aebe','axes.linewidth':.65,'axes.spines.right':False,'axes.spines.top':False,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.axisbelow':True,'grid.color':'#e1e7eb','grid.linewidth':.45,'legend.frameon':False,'legend.fontsize':7})
def title(ax,t):
 ax.set_title(t,loc='left',weight='bold',fontsize=11,pad=11)
def save(f,n):
 f.savefig(O/(n+'.png'),dpi=350,facecolor='white');plt.close(f)
def shade(ax,y,color,alpha=.08):
 ax.add_patch(Rectangle((0,y-.46),1,.92,facecolor=color,alpha=alpha,zorder=-2))
def label(ax,y,x,t,color=ink,bold=False,ha='right',size=8):
 ax.text(x,y,t,ha=ha,va='center',color=color,weight='bold' if bold else 'normal',fontsize=size)
def pointlabels(ax,vals,fmt):
 for i in worst:
  p=Y[i];v=vals[i];clr=red if not gate[i] else teal
  if fmt!='%':clr=teal if cont[i] else red
  xx=(ax.get_xlim()[0]+.14*np.ptp(ax.get_xlim())) if p<5 else (ax.get_xlim()[1]-.15*np.ptp(ax.get_xlim()))
  yy=(ax.get_ylim()[1]-.075*np.ptp(ax.get_ylim())) if err[-1,i]>0 else (ax.get_ylim()[0]+.09*np.ptp(ax.get_ylim()))
  if fmt=='%' and p<5:yy=6.6
  t=ids[i][-3:]+'  '+(f'{err[-1,i]/p*100:+.2f}%' if fmt=='%' else f'{err[-1,i]:+.3f} kg')
  ax.annotate(t,(p,v),(xx,yy),ha='center',va='center',color=clr,weight='bold',fontsize=7.5,bbox=dict(fc='white',ec=clr,lw=.7,pad=1.6),arrowprops=dict(arrowstyle='-|>',lw=1,color=clr,shrinkB=3))
def curve(ax,m,b,color,name,ls='-'):
 x=np.sort(ape[m,b]);ax.step(np.r_[0,x,100],np.r_[0,100*np.arange(1,len(x)+1)/len(x),100],where='post',label=name,color=color,ls=ls,lw=1)
f=plt.figure(figsize=(12,3.98))
a,b,c=[f.add_axes(rect) for rect in [(.01,.108,.35,.757),(.412,.147,.254,.718),(.728,.147,.26,.718)]]
a.axis('off');a.set(xlim=(0,1),ylim=(-.8,11.7))
for ax,txt in zip([a,b,c],['a   Model comparison','b   Predicted and measured weight','c   Cumulative error distribution']):title(ax,txt)
for j,t in [(11.25,'Development · five-fold CV (128)'),(4.7,'3D + RGB · holdout')]:
 for x,v in [(.01,t),(.845,'MAPE'),(.99,'R²')]:label(a,j,x,v,bold=True,ha='left' if x==.01 else 'right')
shade(a,5.9,blue)
xx=lambda x:.215+x*.025
for tick in range(0,21,5):
 a.plot([xx(tick)]*2,[-.5,10.85],lw=.5,color='#e4e9eb',zorder=-1)
 label(a,-.99,xx(tick),str(tick),ha='center')
a.plot([xx(0),xx(20)],[-.5]*2,color=grey,lw=.6)
label(a,-1.69,xx(10),'MAPE (%) with 95% CI',ha='center')
sets=[dev&cont]*6+[hold,hold&gate,hold&cont,hold&cont&gate]
for j,(name,s,col) in enumerate(zip(['Raw cloud','RGB only','Volume','Vol. + area','3D only','3D + RGB','All 42','Gated 32/42','Cont. 31','Gated 24/31'],sets,[blue]*6+[red,teal,gold,purple])):
 m=min(j,5);v=ape[m,s];lo,hi=np.percentile(np.random.default_rng(20261211).choice(v,(10000,len(v))).mean(1),[2.5,97.5]);r2=1-(err[m,s]**2).sum()/((Y[s]-Y[s].mean())**2).sum()
 y=10.4-j*.9 if j<6 else 3.72-(j-6)*.92
 if j in (6,7):shade(a,y,col)
 for x,t in [(.205,name),(.845,f'{v.mean():.2f}'),(.99,f'{r2:.3f}')]:label(a,y,x,t,col,j in (5,6,7))
 a.errorbar(xx(v.mean()),y,xerr=[[(v.mean()-lo)*.025],[(hi-v.mean())*.025]],color=col,fmt='o',markersize=4,capsize=2,lw=1.3)
b.set(xlim=(2,10),ylim=(2,10),xlabel='Scale weight (kg)',ylabel='Predicted weight (kg)')
b.grid();x=np.arange(2,11);b.plot(x,x,'--',lw=.9,color=grey);b.fill_between(x,.9*x,1.1*x,color=blue,alpha=.095)
for s,t,col,m in [(dev,'Development (169)',blue,'o'),(hold&gate,'Retained (32)',teal,'D'),(hold&~gate,'Flagged (10)',red,'^')]:
 b.scatter(Y[s],P[-1,s],label=t,c=col,s=13 if m=='o' else 21,alpha=.8 if m=='o' else 1,marker=m,ec='white',lw=.35)
b.legend(loc='upper left',handletextpad=.25);pointlabels(b,P[-1],'%')
c.set(xlim=(0,100),ylim=(0,103),xlabel='Absolute percentage error (%)',ylabel='Geese within threshold (%)')
d=c.inset_axes([.44,.48,.54,.4]);d.set(xlim=(0,25),ylim=(0,100),xticks=np.arange(0,26,5),yticks=[0,50,100]);d.tick_params(labelsize=6)
for ax in [c,d]:
 ax.grid();ax.axvline(10,color=grey,ls=':',lw=.65)
 for v in [(0,dev&cont,purple,'Raw cloud · dev 128','--'),(2,dev&cont,grey,'Volume · dev 128','--'),(5,dev&cont,blue,'3D + RGB · dev 128'),(5,hold,red,'All 42'),(5,hold&gate,teal,'Gated 32/42'),(5,hold&cont,gold,'Continuous 31',':')]:curve(ax,*v)
c.legend(loc='lower right',labelspacing=.3)
save(f,'fig16')
f=plt.figure(figsize=(10.4,3.75))
a,b=[f.add_axes(r) for r in [(.066,.17,.4,.65),(.509,.068,.484,.752)]]
for ax,t in [(a,'a   Signed residuals by acquisition period'),(b,'b   Holdout error and sensitivity to large errors')]:
 f.text(ax.get_position().x0,.93,t,weight='bold',fontsize=11)
a.grid();a.set(xlim=(2.4,10),ylim=(-3.25,2.4),xlabel='Scale weight (kg)',ylabel='Predicted − measured weight (kg)')
a.axhline(0,color=grey,ls='--',lw=.9)
for s,col,m,t in [(dev&cont,'#92b6d1','o','Dev · continuous (128)'),(dev&~cont,purple,'s','Dev · midday (41)'),(hold&cont,teal,'^','Holdout · continuous (31)'),(hold&~cont,red,'D','Holdout · midday (11)')]:
 a.scatter(Y[s],err[-1,s],label=t,c=col,marker=m,ec='white',lw=.35,s=14 if (s&dev).any() else 26,alpha=.92)
a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.97),handletextpad=.24,columnspacing=.7,labelspacing=.2,fontsize=7.5)
pointlabels(a,err[-1],'kg')
b.axis('off');b.set(xlim=(0,1),ylim=(-.58,7.2))
for y,t in [(6.99,'Evaluation group'),(4.69,'Sensitivity analysis only'),(2.02,'Quality and period subsets')]:
 label(b,y,.012,t,ink if y>6 else grey,True,'left')
for x,t,u in [(.371,'n',''),(.695,'MAPE','(%)'),(.829,'MedAPE','(%)'),(.987,'RMSE','(kg)')]:
 label(b,6.99,x,t,bold=True);label(b,6.56,x,u,grey,size=7)
for y in [6.25,2.39,-.48]:b.axhline(y,color=grey,lw=.75)
for y,name,s,col in [(5.65,'All holdouts',hold,blue),(3.86,'Without '+ids[worst[0]][-3:],hold&~np.isin(ids,ids[worst[:1]]),grey),(2.9,'Without '+' and '.join(v[-3:] for v in ids[worst]),hold&~np.isin(ids,ids[worst]),grey),(1.18,'Quality gate',hold&gate,teal),(.15,'Continuous period',hold&cont,ink)]:
 v=ape[-1,s];r=np.sqrt((err[-1,s]**2).mean());bold=col in [blue,teal]
 if bold:shade(b,y,col)
 label(b,y,.012,name,col,bold,'left',7.6)
 for x,t in [(.371,s.sum()),(.695,f'{v.mean():.2f}'),(.829,f'{np.median(v):.2f}'),(.987,f'{r:.3f}')]:label(b,y,x,str(t),col,bold)
 b.barh(y,v.mean()*.014,left=.394,height=.35,color=col)
 print(name,s.sum(),v.mean(),np.median(v),r)
save(f,'figS3')
f,(a,b)=plt.subplots(1,2,figsize=(6.75,2.65));f.subplots_adjust(left=.065,right=.985,bottom=.21,top=.83,wspace=.22)
data=rows('Results/erosion.csv')[:12]
x=[0]+[int(r['feature'][-2:]) for r in data[1:]]
v=lambda k:np.array([float(r[k]) for r in data])
for ax,t,k,col in [(a,'a   Volume CV (%)','median_cv',teal),(b,'b   Spearman correlation','rho_weight',ink)]:
 ax.grid();ax.set_xlabel('Inward offset (mm)');ax.plot(x,v(k),'-o',color=col,lw=1.1,ms=3.6);title(ax,t)
a.fill_between(x,v('q1'),v('q3'),color=teal,alpha=.14)
save(f,'figS8')
