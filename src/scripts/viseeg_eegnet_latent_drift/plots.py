"""Static publication/export figures. Each figure has PNG and vector PDF."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse,Patch
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap,TwoSlopeNorm
from .common import *

FIG=REPORT/'figures'
COLORS=['#6b4c9a','#1781b5','#e18324','#25855a','#cf4b59']
GCOL=['#636363','#bd8521','#54a5a5','#2573b8','#d24944']
GR=['source_holdout','added_train_767','validation_376','ses-26111701','ses-26111702']
GL=['11-08 留出','11-11 新增训练','11-11 选模验证','11-17 第一场','11-17 第二场']

def setup():
 FIG.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10,'axes.titlesize':11,'figure.dpi':110,'savefig.dpi':160,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):
 fig.savefig(FIG/(name+'.png'),bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

def axes_info(ax,key,bounds):
 p=np.load(OUT/f'pca_{key}.npz');v=p['explained_variance_ratio'];ax.set(xlim=bounds[0],ylim=bounds[1],xlabel=f'PC1（源方差 {v[0]*100:.1f}%）',ylabel=f'PC2（源方差 {v[1]*100:.1f}%）');ax.grid(alpha=.13);ax.set_aspect('equal',adjustable='box')

def bounds_for(coords,mask):
 q=coords[mask,:2];mi=q.min(0);ma=q.max(0);pad=(ma-mi)*.055;return [(mi[i]-pad[i],ma[i]+pad[i]) for i in range(2)]

def class_legend(fig):
 fig.legend(handles=[Line2D([0],[0],marker='o',linestyle='',color=co,label=cn) for co,cn in zip(COLORS,CN)],loc='lower center',ncol=5,bbox_to_anchor=(.5,-.10))

def pca_panels(key='Frozen',sessions=False,zoom=False):
 m=metadata();coords=np.load(OUT/f'coordinates_{key}.npy');p=np.load(OUT/f'pca_{key}.npz');centers=(p['reference_centers']-p['mean'])@p['components'][:2].T;g=groups(m)
 names=[k for k in g if k.startswith('ses-')] if sessions else GR
 titles=[k.replace('ses-26','') for k in names] if sessions else GL
 ncol=5;nr=int(np.ceil(len(names)/ncol));fig,axs=plt.subplots(nr,ncol,figsize=(19,3.8*nr),squeeze=False)
 bounds=bounds_for(coords,m.display.to_numpy())
 if zoom:
  # Same source-derived limits in every panel; retain full-range companion and label omitted points.
  q=coords[m.source_train,:2];lim=np.max(np.abs(q),axis=0)*1.4;bounds=[(-lim[0],lim[0]),(-lim[1],lim[1])]
 for ax,k,title in zip(axs.flat,names,titles):
  ids=g[k]
  for c in range(5):
   ix=ids[m.loc[ids,'label'].to_numpy()==c];ax.scatter(coords[ix,0],coords[ix,1],s=11,alpha=.52,c=COLORS[c],edgecolors='none',rasterized=True);ax.scatter(*centers[c],s=90,facecolors='none',edgecolors=COLORS[c],marker='*',linewidths=1.2,zorder=5)
  out=((coords[ids,0]<bounds[0][0])|(coords[ids,0]>bounds[0][1])|(coords[ids,1]<bounds[1][0])|(coords[ids,1]>bounds[1][1])).sum()
  ax.set_title(f'{title} · n={len(ids)}'+(f'\n视野外 {out} 点' if zoom else ''));axes_info(ax,key,bounds)
 for ax in axs.flat[len(names):]:ax.set_visible(False)
 v=p['explained_variance_ratio'][:2].sum()*100
 fig.suptitle(f'{key}：按场次分面、按位置着色 | PC1+2 = {v:.2f}% 源方差\n空心星为源训练500的类中心；'+('源范围放大视图；全部点保留在全范围图和64维分析' if zoom else '统一全范围坐标，包含全部展示点'),y=1.03,fontsize=14);class_legend(fig);fig.tight_layout()
 save(fig,('expanded' if key.startswith('Expanded') else 'frozen')+('_session' if sessions else '_roles')+('_zoom' if zoom else '_full'))

def class_panels():
 m=metadata();co=np.load(OUT/'coordinates_Frozen.npy');p=np.load(OUT/'pca_Frozen.npz');cent=(p['reference_centers']-p['mean'])@p['components'][:2].T;g=groups(m);bounds=bounds_for(co,m.display.to_numpy())
 for zoom in [False,True]:
  b=bounds
  if zoom:
   lim=np.max(np.abs(co[m.source_train,:2]),axis=0)*1.4;b=[(-lim[0],lim[0]),(-lim[1],lim[1])]
  fig,axs=plt.subplots(1,5,figsize=(20,4.4))
  for c,ax in enumerate(axs):
   counts=[];outside=0
   for name,color in zip(GR,GCOL):
    ids=g[name];ids=ids[m.loc[ids,'label'].to_numpy()==c];v=co[ids,:2];counts.append(len(ids));ax.scatter(v[:,0],v[:,1],s=9,c=color,alpha=.42,rasterized=True);mu=v.mean(0);ax.annotate('',xy=mu,xytext=cent[c],arrowprops=dict(arrowstyle='->',color=color,lw=1.8));ax.scatter(*mu,c=color,s=35,marker='D',zorder=5)
    outside+=((v[:,0]<b[0][0])|(v[:,0]>b[0][1])|(v[:,1]<b[1][0])|(v[:,1]>b[1][1])).sum()
    cov=np.cov(v.T)
    if len(v)>=10 and np.linalg.matrix_rank(cov)==2:
     val,vec=np.linalg.eigh(cov);ang=np.degrees(np.arctan2(vec[1,1],vec[0,1]));ell=Ellipse(mu,2*np.sqrt(5.991*val[1]),2*np.sqrt(5.991*val[0]),angle=ang,fill=False,color=color,alpha=.45,lw=.8);ax.add_patch(ell)
   ax.scatter(*cent[c],s=100,c='black',marker='*',zorder=6);ax.set_title(f'{CN[c]} | n='+('/'.join(map(str,counts)))+(f'\n视野外 {outside} 点' if zoom else ''));axes_info(ax,'Frozen',b)
  fig.suptitle('同一位置跨场变化 · Frozen 源500的共同 PCA（41.52% 源方差）\n箭头=源类中心→组类中心；椭圆=二维协方差的95%散布轮廓，并非均值置信区间',fontsize=14,y=1.06)
  fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(GCOL,GL)],loc='lower center',ncol=5,bbox_to_anchor=(.5,-.16));fig.tight_layout();save(fig,'frozen_by_class_'+('zoom' if zoom else 'full'))

def tsne_plots():
 names=['tsne_p30_s42','tsne_p15_s42','tsne_p50_s42','tsne_p30_s7'];base=pd.read_csv(OUT/(names[0]+'.csv'));sessions=sorted(base.session.unique());palette=plt.get_cmap('tab20');colors={s:palette(i) for i,s in enumerate(sessions)}
 for name in names:
  t=pd.read_csv(OUT/(name+'.csv'));fig,axs=plt.subplots(1,2,figsize=(15,6))
  for c in range(5):
   q=t[t.label==c];axs[0].scatter(q.x,q.y,s=9,color=COLORS[c],alpha=.65,label=CN[c],rasterized=True)
  for s in sessions:
   q=t[t.session==s];axs[1].scatter(q.x,q.y,s=9,color=colors[s],alpha=.65,label=s.replace('ses-26',''),rasterized=True)
  axs[0].legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,-.15));axs[1].legend(ncol=3,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.32))
  for ax in axs:ax.set(xlabel='t-SNE 1',ylabel='t-SNE 2');ax.set_aspect('equal',adjustable='box')
  axs[0].set_title('同一批1719坐标 · 按位置');axs[1].set_title('同一批1719坐标 · 按场次');fig.suptitle(name+' | 联合离线嵌入；距离/漂移结论使用原始64维',fontsize=14);fig.tight_layout();save(fig,name)

def heatmaps():
 cg=pd.read_csv(OUT/'class_geometry.csv');g=cg[cg.model.eq('Frozen')];names=[k for k in groups(metadata()) if k.startswith('ses-')];fig,axs=plt.subplots(1,5,figsize=(19,10))
 cols=['standardized_drift','residual_drift','scatter_ratio','scaled_margin','recall'];titles=['类中心位移 / 源散布','去共同平移后 / 源散布','类内散布 / 源散布','分类余量 / 源余量SD','召回率']
 for ax,col,title in zip(axs,cols,titles):
  a=g.pivot(index='group',columns='label',values=col).reindex(names).to_numpy();kw={'cmap':'viridis','vmin':0,'vmax':np.nanmax(a)}
  if col=='scaled_margin':kw={'cmap':'RdBu','norm':TwoSlopeNorm(vcenter=0,vmin=min(-.1,np.nanmin(a)),vmax=max(.1,np.nanmax(a)))}
  if col=='recall':kw['vmax']=1
  im=ax.imshow(a,aspect='auto',**kw);ax.set_title(title);ax.set_xticks(range(5),CN);ax.set_yticks(range(len(names)),[s.replace('ses-26','') for s in names]);ax.tick_params(axis='y',labelsize=9)
  for i,name in enumerate(names):
   for c in range(5):
    row=g[(g.group==name)&(g.label==c)].iloc[0];v=a[i,c];txt=f'{v:.2f}\nn={row.n}' if np.isfinite(v) else f'NA\nn={row.n}';ax.text(c,i,txt,ha='center',va='center',fontsize=7,color='white' if np.isfinite(v) and col!='scaled_margin' and v<kw['vmax']*.65 else 'black')
  fig.colorbar(im,ax=ax,fraction=.045,pad=.03)
 fig.suptitle('Frozen：逐场、逐位置的64维变化与解码（小样本格保留 n；缺类的共同平移残差为 NA）',fontsize=14);fig.tight_layout();save(fig,'frozen_geometry_decoding_heatmap')
 ov=pd.read_csv(OUT/'group_metrics.csv');ov=ov[ov.model.eq('Frozen')].set_index('group').loc[GR];dist=pd.read_csv(OUT/'interclass_distances.csv');fig,axs=plt.subplots(1,2,figsize=(14,4.7));x=np.arange(5);axs[0].bar(x,ov.common_energy_fraction*100,color=GCOL);axs[0].set(xticks=x,xticklabels=GL,ylabel='共同平移占五类位移平方和（%）',ylim=(0,100));axs[0].tick_params(axis='x',rotation=20)
 for i,v in enumerate(ov.common_energy_fraction):axs[0].text(i,v*100+2,f'{v*100:.1f}%',ha='center')
 pairs=[(i,j) for i in range(5) for j in range(i+1,5)];a=np.array([[dist[(dist.model=='Frozen')&(dist.group==g)&(dist.class_a==i)&(dist.class_b==j)].ratio.iloc[0] for i,j in pairs] for g in GR]);im=axs[1].imshow(a,cmap='RdBu_r',norm=TwoSlopeNorm(vcenter=1,vmin=min(.99,a.min()),vmax=max(1.01,a.max())),aspect='auto');axs[1].set_xticks(range(10),[CN[i]+'-'+CN[j] for i,j in pairs],rotation=45);axs[1].set_yticks(range(5),GL);axs[1].set_title('10 对类中心距离 / 源中心距离（1=不变）')
 for i in range(5):
  for j in range(10):axs[1].text(j,i,f'{a[i,j]:.1f}',ha='center',va='center',fontsize=8)
 fig.colorbar(im,ax=axs[1]);fig.tight_layout();save(fig,'translation_and_interclass')

def pairs_plot():
 m=metadata();ids=m.index[m.display&m.session.eq('ses-26111702')&m.label.eq(0)].to_numpy();assert len(ids)==50
 methods=['Frozen','Moments','S1_seed0'];data=[bundle(k) for k in methods];p=pd.read_csv(OUT/'paired_trial_transitions.csv');pair=p[(p.before=='Frozen')&(p.session=='ses-26111702')&(p.label==0)].set_index('trial_uid').loc[m.loc[ids,'trial_uid']]
 # Exact UID order in a companion table; the display index is not a new trial identity.
 table=m.loc[ids].copy();table.insert(0,'figure_index',np.arange(1,51))
 for key,a in zip(methods,data):table[key+'_prediction']=a['logits'][ids].argmax(1)
 table.to_csv(OUT/'center50_figure_index.csv',index=False)
 fig,axs=plt.subplots(4,1,figsize=(17,10),gridspec_kw={'height_ratios':[1.2,1.7,1.7,1.2]},sharex=True);x=np.arange(1,51)
 pred=np.stack([a['logits'][ids].argmax(1) for a in data]);axs[0].imshow(pred,cmap=ListedColormap(COLORS),vmin=-.5,vmax=4.5,aspect='auto',extent=[.5,50.5,2.5,-.5]);axs[0].set_yticks(range(3),['Frozen 17/50','Moments 5/50','S1 seed0 4/50']);axs[0].set_title('第二场全部50个真实中心试次 · 按 onset 排序，编号映射见 CSV')
 for j,(key,a) in enumerate(zip(methods,data)):
  l=a['logits'][ids];margin=l[:,0]-l[:,1:].max(1);axs[1].plot(x,margin,'o-',ms=3,lw=.8,label=key,color=['#444444','#d24944','#2573b8'][j])
 axs[1].axhline(0,c='black',lw=.7);axs[1].set_ylabel('中心 − 最高错误类\nlogit（动态竞争类）');axs[1].legend(ncol=3)
 for j,(key,a) in enumerate(zip(methods,data)):
  gap=a['logits'][ids,0]-a['logits'][ids,4];axs[2].plot(x,gap,'o-',ms=3,lw=.8,label=key,color=['#444444','#d24944','#2573b8'][j])
 axs[2].axhline(0,c='black',lw=.7);axs[2].set_ylabel('中心 − 右\nlogit（固定竞争类）')
 states=['correct_to_wrong','wrong_to_correct','stay_correct','stay_wrong'];labels=['对→错 13（11→右）','错→对 1','保持对 4','保持错 32'];colors=['#c94748','#25855a','#467caf','#bdbdbd']
 for state,label,color in zip(states,labels,colors):
  sel=pair.transition.to_numpy()==state;axs[3].bar(x[sel],pair.margin_change.to_numpy()[sel],color=color,label=label,width=.8)
 axs[3].axhline(0,c='black',lw=.7);axs[3].set_ylabel('Moments − Frozen\n余量变化');axs[3].set_xlabel('试次图中编号（1–50；所有试次均保留）');axs[3].set_xticks(x);axs[3].tick_params(axis='x',labelsize=7);axs[3].legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,-.8))
 fig.legend(handles=[Patch(color=co,label=cn) for co,cn in zip(COLORS,CN)],loc='upper center',ncol=5,bbox_to_anchor=(.5,1.035));fig.tight_layout();save(fig,'center50_predictions_margins')
 # All50 paired arrows in shared PCA; full range and same source-based zoom, no hidden sample selection.
 pca=np.load(OUT/'pca_Frozen.npz');allco=[np.load(OUT/f'coordinates_{k}.npy') for k in methods];lim=np.max(np.abs(allco[0][m.source_train,:2]),axis=0)*1.4;zoom=[(-lim[0],lim[0]),(-lim[1],lim[1])];full=bounds_for(np.concatenate([co[ids] for co in allco]),np.ones(150,dtype=bool));fig,axs=plt.subplots(2,2,figsize=(13,10))
 for j,(before,after) in enumerate([(0,1),(1,2)]):
  for row,bounds in enumerate([full,zoom]):
   ax=axs[row,j];a=allco[before][ids,:2];b=allco[after][ids,:2];col=np.array(COLORS)[pred[after]]
   ax.quiver(a[:,0],a[:,1],b[:,0]-a[:,0],b[:,1]-a[:,1],color=col,angles='xy',scale_units='xy',scale=1,width=.004,alpha=.65);ax.scatter(a[:,0],a[:,1],s=15,facecolors='none',edgecolors=col);ax.scatter(b[:,0],b[:,1],s=18,c=col)
   off=((a[:,0]<bounds[0][0])|(a[:,0]>bounds[0][1])|(a[:,1]<bounds[1][0])|(a[:,1]>bounds[1][1])|(b[:,0]<bounds[0][0])|(b[:,0]>bounds[0][1])|(b[:,1]<bounds[1][0])|(b[:,1]>bounds[1][1])).sum();ax.set_title(f'{methods[before]} → {methods[after]} | '+('全范围' if row==0 else f'源范围放大，{off} 对超出视野'));axes_info(ax,'Frozen',bounds)
 fig.suptitle('第二场中心类50个配对移动 · 颜色=适配后的预测位置；空心=前、实心=后',fontsize=14);class_legend(fig);fig.tight_layout();save(fig,'center50_paired_pca')
 # Reference for both sessions and every true class.
 summary=pd.read_csv(OUT/'paired_transition_summary.csv');fig,axs=plt.subplots(2,2,figsize=(13,8))
 for row,session in enumerate(['ses-26111701','ses-26111702']):
  for col,(before,after) in enumerate([('Frozen','Moments'),('Moments','S1_seed0')]):
   q=summary[(summary.session==session)&(summary.before==before)&(summary.after==after)].set_index('label').reindex(range(5));a=q[states].to_numpy();ax=axs[row,col];bottom=np.zeros(5)
   for k in range(4):ax.bar(np.arange(5),a[:,k],bottom=bottom,color=colors[k],label=labels[k].split(' ')[0]);bottom+=a[:,k]
   ax.set(xticks=range(5),xticklabels=CN,ylabel='试次数',title=f'{session} | {before}→{after}')
   for c in range(5):ax.text(c,bottom[c]+1,f'{q.correct_before.iloc[c]}→{q.correct_after.iloc[c]}',ha='center')
 fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,loc='lower center');fig.tight_layout(rect=(0,.04,1,1));save(fig,'paired_all_classes_reference')

def controls_plots():
 t=pd.read_csv(OUT/'split_half_reference.csv');fig,axs=plt.subplots(1,2,figsize=(13,5))
 for ax,s in zip(axs,['ses-26111701','ses-26111702']):
  q=t[t.group==s].set_index('label').reindex(range(5));y=np.arange(5);ax.barh(y,q.within_q95,color='#d9e3ed',height=.6,label='同块分半距离95分位');ax.plot(q.cross_matched_median,y,'D',c='#bd493b',label='等样本跨源距离中位数');ax.plot(q.full_drift,y,'x',c='black',label='完整样本对源中心距离')
  ax.set(yticks=y,yticklabels=CN,xlabel='距离 / 对应源类散布',title=s);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
 fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3);fig.suptitle('同场自然波动参照：1000次按类×块匹配分半（描述性阈值，非显著性检验）');fig.tight_layout(rect=(0,.07,1,.95));save(fig,'split_half_reference')
 q=pd.read_csv(OUT/'mode_control_future_gap.csv').query('model == "Frozen"').set_index('label').reindex(range(5));m=metadata();fig,axs=plt.subplots(1,2,figsize=(13,4.7));x=np.arange(5)
 axs[0].bar(x-.18,q.raw_inter_session_gap,.36,label='原样本比例');axs[0].bar(x+.18,q.controlled_inter_session_gap,.36,label='共同源 M/S 权重');axs[0].set(xticks=x,xticklabels=CN,ylabel='第二场−第一场类中心距离 / 源散布');axs[0].legend()
 w=pd.read_csv(OUT/'mode_control_weights.csv').query('control == "future_two" & mode == "M"').set_index('label').reindex(range(5));axs[1].plot(x,w.weight*100,'ko-',label='共同源 M 比例')
 for s,color,label in zip(['ses-26111701','ses-26111702'],GCOL[-2:],GL[-2:]):
  q=m[m.display&m.session.eq(s)];v=q.groupby('label').presentation_mode.apply(lambda x:(x=='M').mean());axs[1].plot(x,v.reindex(range(5))*100,'o-',c=color,label=label)
 axs[1].set(xticks=x,xticklabels=CN,ylabel='混合呈现 M 占比（%）',ylim=(0,100));axs[1].legend();fig.suptitle('共同呈现模式权重后，两场的类中心差距没有缩小（非因果调整）');fig.tight_layout();save(fig,'mode_composition_control')

def expanded_comparison():
 q=pd.read_csv(OUT/'group_metrics.csv');names=['Frozen','Expanded_seed0','Expanded_seed1','Expanded_seed2'];fig,axs=plt.subplots(1,3,figsize=(15,4.8))
 for ax,group,title in zip(axs,['ses-26111701','ses-26111702','date_1117'],['11-17 第一场','11-17 第二场','11-17 合并']):
  for j,k in enumerate(names):
   row=q[(q.model==k)&(q.group==group)].iloc[0];ax.scatter(row.mean_standardized_drift,row.balanced_accuracy*100,s=80,c=['black','#2573b8','#25855a','#bd8521'][j],marker='*' if j==0 else 'o');ax.annotate(k.replace('Expanded_',''),(row.mean_standardized_drift,row.balanced_accuracy*100),xytext=(5,5),textcoords='offset points',fontsize=9)
  ax.set(title=title,xlabel='五类平均标准化位移（各自源尺度）',ylabel='BA（%）');ax.margins(.2);ax.grid(alpha=.2)
 fig.suptitle('Expanded：所有 seed 在两场均提高 BA、减小平均标准化位移；不同模型 PCA 坐标不作对齐',fontsize=13);fig.tight_layout();save(fig,'expanded_accuracy_vs_drift')

def plots():
 setup()
 for zoom in [False,True]:
  pca_panels(zoom=zoom);pca_panels(sessions=True,zoom=zoom);pca_panels(key='Expanded_seed0',zoom=zoom)
 class_panels();class_session_panels();tsne_plots();heatmaps();pairs_plot();controls_plots();expanded_comparison()
 print('FIGURES',len(list(FIG.glob('*.png'))),flush=True)

def class_session_panels():
 """Complement the role/date aggregate with every individual session in each class."""
 m=metadata();g=groups(m);sessions=[s for s in g if s.startswith('ses-')];co=np.load(OUT/'coordinates_Frozen.npy');p=np.load(OUT/'pca_Frozen.npz');ref=(p['reference_centers']-p['mean'])@p['components'][:2].T
 colors={}
 for prefix,cmap in [('ses-261108','Greys'),('ses-261111','Blues'),('ses-261117','Oranges')]:
  ss=[s for s in sessions if s.startswith(prefix)]
  for s,t in zip(ss,np.linspace(.4,.95,len(ss))):colors[s]=plt.get_cmap(cmap)(t)
 for zoom in [False,True]:
  b=bounds_for(co,m.display.to_numpy())
  if zoom:
   lim=np.max(np.abs(co[m.source_train,:2]),axis=0)*1.4;b=[(-lim[0],lim[0]),(-lim[1],lim[1])]
  fig,axs=plt.subplots(1,5,figsize=(20,4.7))
  for c,ax in enumerate(axs):
   outside=0;total=0
   for s in sessions:
    ids=g[s];ids=ids[m.loc[ids,'label'].to_numpy()==c];v=co[ids,:2];total+=len(v)
    if not len(v):continue
    color=colors[s];ax.scatter(v[:,0],v[:,1],s=8,c=[color],alpha=.45,rasterized=True);mu=v.mean(0);ax.annotate('',xy=mu,xytext=ref[c],arrowprops=dict(arrowstyle='->',color=color,lw=1));ax.scatter(*mu,s=22,c=[color],marker='D')
    outside+=((v[:,0]<b[0][0])|(v[:,0]>b[0][1])|(v[:,1]<b[1][0])|(v[:,1]>b[1][1])).sum()
   ax.scatter(*ref[c],s=90,marker='*',c='black',zorder=6);ax.set_title(f'{CN[c]} · 总n={total}'+(f' · 视野外{outside}' if zoom else ''));axes_info(ax,'Frozen',b)
  fig.suptitle('同一位置、全部15个展示场 · 灰=11-08，蓝=11-11，橙=11-17；深浅区分场次\n箭头=源类中心→该场类中心（小样本场仅描述，逐格n见热图）；共同PCA覆盖41.52%源方差',fontsize=13,y=1.06)
  fig.legend(handles=[Patch(color=colors[s],label=s.replace('ses-26','')+f' n={len(g[s])}') for s in sessions],loc='lower center',bbox_to_anchor=(.5,-.20),ncol=8,fontsize=9);fig.tight_layout();save(fig,'frozen_by_class_sessions_'+('zoom' if zoom else 'full'))
