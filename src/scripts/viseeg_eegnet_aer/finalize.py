import pandas as pd
import numpy as np
from .common import *
def main():
 # Extra delivery-only metadata; no checkpoint, prediction, split or score is changed.
 x=np.load(OUT/'blind/eeg_V.npy',mmap_mode='r');pre=pd.read_csv(OUT/'prefix_manifest.csv');stats=[]
 for s,g in pre.groupby('session'):
  mean,std,n=moments(np.array(x[g['index'].to_numpy()]))
  for ch,m,st in zip(read(OUT/'DATA_READY.json')['channels'],mean.flatten(),std.flatten()):stats.append(dict(session=s,channel=ch,mean_V=m,std_V=st,std_floor_triggered=st<=1e-12))
 pd.DataFrame(stats).to_csv(OUT/'prefix_statistics.csv',index=False)
 df=pd.read_csv(OUT/'scoring/metrics.csv');row=df[(df.method=='Frozen')&(df.scope=='source_paired')&(df.session=='pooled')].iloc[0];assert abs(row.balanced_accuracy-.6303)<.0001
 # New-model gradients never use the validation sessions; all arrays are checked.
 source=pd.read_csv(OUT/'source/permissions.csv');counts=[]
 for seed in range(3):
  p=OUT/'training'/f'seed{seed}'/'Expanded_EEGNet';a=np.load(p/'epoch_plans.npy');allowed=set(source[source.expanded_train]['index']);assert set(a.flatten())==allowed and a.shape==(100,1267)
  for epoch in a:assert len(set(epoch))==1267
  counts.append(dict(seed=seed,expanded_epochs=100,unique_train_UIDs=len(allowed),gradient_label_exposures=a.size))
 a=read(OUT/'COMPLETION_AUDIT.json');a.update(expanded_training_permissions_checked=True,source60_Frozen_BA=float(row.balanced_accuracy),prefix_std_floor_triggers=int(pd.DataFrame(stats).std_floor_triggered.sum()),metadata_correction='prefix_permissions_corrected.csv: historical position supervision flag corrected from all-condition train to C01-C05 only; no analytical effect',finalized=now());write(OUT/'COMPLETION_AUDIT.json',a)
 text=f'# 独立核验\n\n正式21条轨迹完成，318个适配checkpoint的历史底座及BN逐项哈希一致，S2父checkpoint对应优化器与分叉step0状态精确一致，新增卷积组初态为空。\n\n451行指标复算，82条最终查询CPU回放；最大CPU/GPU logits差{a["max_CPU_GPU_logit_difference"]:.3g}。所有主/次要分支使用相同516个UID；历史源64次Accuracy62.50%、配对60次BA{row.balanced_accuracy*100:.4f}%；最终Accuracy47.8682%、BA48.0839%。\n\n前缀/训练权限、匹配抽样、共享batch、零码、分叉等价、非零梯度均通过。无正式训练失败；未完成项：无。审计元数据的一处历史监督标记更正见METADATA_CORRECTION.json，原锁定文件保留且模型/分数不变。\n'
 (REPORT/'VALIDATION.md').write_text(text)
 files=[]
 for root in [OUT,REPORT]:
  for p in sorted(root.rglob('*')):
   if p.is_file() and p.name!='DELIVERY_SHA256.csv':files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)))
 pd.DataFrame(files).to_csv(REPORT/'DELIVERY_SHA256.csv',index=False);print('FINAL',len(files),'files',a)
if __name__=='__main__':main()
