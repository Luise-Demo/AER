import argparse,shutil,sys,platform
import pandas as pd
import torch
from .common import *
def lock():
 assert read(OUT/'smoke/audit.json')['passed']
 text='''# EEGNet 两阶段 AER 锁定方案 · 2026-12-03

主体规格与补充条款完整快照保存在输出 specification/，补充条款优先。唯一配置 position5_primary，运行代号20261203_sub87737672_eegnet_aer；日期为登记日，sub为被试，eegnet为历史seed42底座，aer为输入及逐点卷积适配。primary只指主划分，不启用two_test_dates_role。

源权限由本轮session表、发布trial原身份和onset_sample共同生成。源11-08仅从原train全条件取前16，其他场从全部QC取前16；prefix标签不进入本轮AER训练/选模。历史底座原500个训练trial包含46个位置前缀，Expanded普通模型也按明确例外使用全部历史500；无标签接口不等于历史未监督。源旧validation/test仅诊断。唯一选模集11-11末两场376次。最终11-17两场先盲预测所有后缀，封存后按C01–05评分516次。

模型维度及固定训练超参见config与两份规格。归一化以V为单位，float64矩计算，std下限1e-12V，float64归一化后float32进入模型，不重复归一化。冻结底座包括BN、Dropout关闭；底座前向仍保留对适配输入的梯度。上下文固定EEGNet block2输出37×16，qx150×31，宽度8，独立trial编码后池化。生成头96→8 SiLU→11，显式64维矩输入为零；末层零初始化，静态码零初始化，所有输入修正基非零。输入基/G生成器/batch/新增卷积各用10000/11000/20000/30000+seed独立随机种子。

S1_source5_454：原5场454查询；S1_train12_1221：12场1221查询；S1_train12_454matched：12场固定454查询；S1_static12_1221：相同1221及同batch计划、静态码。matched抽样seed20261202：按session排序先各均匀抽1，再在各类别剩余池无放回补齐99/91/90/88/86。名单预先保存，不重抽。此池含177个历史已监督UID及277个新增UID，与历史500的并集777；不声称总标签完全匹配。

全部S1完整400步；AdamW .001、wd .0001、batch32、clip1。整个候选池按trial等权打乱循环，批末不足则接下一轮；batch内分场计算，CE按总trial数平均，各场正则按该场batch占比加权。
近单位正则：对当前/参考分别定义R(ctx,c)=(||M(c)diag(source_std/ctx_std)-I31||F²+||b(c)+M(c)(source_mean-ctx_mean)/ctx_std||²)/31；加入卷积时再加||ΔW(c)||F²/(||W_frozen||F²+1e-8)。每场R_current+R_reference+||Gc||²+||Udiag(Pc)Vᵀ||F²，系数1e-4。S1/S2固定同一定义；静态参考/当前均用共享码。

S2两分支从S1_train12_1221所选step的完整权重+AdamW状态复制；继续同一预生成600步采样计划，从选中step游标之后取200批。新增pw参数单独加入相同超参的优化器组，初始状态空；Pw零、Uw/Vw非零。0步及每20步保存完整checkpoint和优化器。共同u按两branch验证CE均值最小，平局早步；固定200和各自独立最佳另列。主/固定/独立三种结果不混用，均码针对S1最优及S2pointwise共同u，同checkpoint/seed的12训练场前缀码等权均值，接收者Moments不变。

Expanded_EEGNet：原架构随机初始化seed0/1/2，训练1267唯一trial，训练侧独立mean/std，Adam .001、batch64、完整100epoch；每epoch验证376次，最小CE/最早epoch；只此模型调用原max-norm。原Dropout .5、BN训练/推理规则保持。其batch RNG=40000+seed，与初始化/Dropout分开；checkpoint同时存optimizer和CPU/CUDA RNG可恢复。

历史Frozen/Moments仅各预测一次，seed=-1及SD不适用；适配器seed不代表底座波动。主要评分为516次合并五类BA，另两场分开/等权、Accuracy/F1/recall/CM。缺类诊断BA/F1记NA；主集类别完整。配对差先逐seed再均值样本SD(ddof1)，单位pp。无跨日期显著性检验。当前是单被试、单个历史已公开测试日期回顾性比较。训练前工程检查和已公开历史分数不作为正式训练选择条件。

零码/分叉容差atol2e-5 rtol1e-5，历史概率复核2e-5；最终CPU/GPU回放预定atol2e-4 rtol2e-4。全部候选完整训练，不测试调参。源码/规格/划分/抽样哈希随本文件锁定。
'''
 p=REPORT/'PLAN.md'
 if p.exists():assert p.read_text()==text
 else:p.write_text(text)
 files=[CONFIG,p,OUT/'matched_454.csv',OUT/'source/permissions.csv',OUT/'prefix_manifest.csv',OUT/'historical_base.pt']+list((OUT/'specification').glob('*'))+[Path(__file__).parent/n for n in ['common.py','data.py','model.py','engine.py','run.py','published_eegnet.py']]+[ROOT/'src/body/models/dandi_aer.py',ROOT/'src/body/models/reaching_context_adaptation.py',ROOT/'src/scripts/viseeg_session_classification/common.py']
 payload={str(p):digest(p) for p in files}
 if (OUT/'TRAINING_LOCK.json').exists():assert read(OUT/'TRAINING_LOCK.json')['files']==payload
 else:write(OUT/'TRAINING_LOCK.json',dict(time=now(),files=payload))
 # Only anonymous group routing is provided to the blind process.
 from .data import anon
 source=pd.read_csv(OUT/'source/permissions.csv');write(OUT/'blind/router.json',dict(reference=anon('ses-26110801'),training_sessions=[anon(s) for s in sorted(source[source.aer_train].session.unique())]))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','lock','train','blind','score','report','verify']);parser.add_argument('--device',default='cpu');args=parser.parse_args();torch.set_num_threads(2);seed_all(0);device=torch.device(args.device)
 if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(.15,device)
 if args.stage=='prepare':
  from .data import prepare
  prepare()
 elif args.stage=='smoke':
  from .engine import Data,smoke
  smoke(Data(device))
 elif args.stage=='lock':lock()
 elif args.stage=='train':
  for p,h in read(OUT/'TRAINING_LOCK.json')['files'].items():assert digest(p)==h,p
  from .engine import train
  write(OUT/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform(),device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',deterministic_cudnn=True,TF32=False))
  train(device)
 elif args.stage=='blind':
  from .blind import predict
  predict(device)
 elif args.stage=='score':
  from .score import score
  score()
 elif args.stage=='report':
  from .report import report
  report()
 elif args.stage=='verify':
  from .verify import verify
  verify()
if __name__=='__main__':main()
