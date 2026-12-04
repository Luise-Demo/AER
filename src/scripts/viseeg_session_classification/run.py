"""CLI stages isolate source development/training from blind prediction and scoring."""
import argparse
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from .common import *

def plan(c,out,report):
    assert read(out/'smoke/audit.json')['passed']
    plantext='''# VISEEG 三任务分类实验训练前登记

登记日期：2026-12-01（北京时间）。这是单被试 sub-87737672、源日 11-08、目标日 11-11/17 的刺激条件分类实验。所有任务方案在目标预测与评分前统一锁定。主任务 position5；rotation5/brightness4 无论方向全部报告。

## 配置与数据权限

配置总代号 `sub87737672_g5_teacher`：sub87737672 为唯一被试；g5 为 fixed_self_mask 统计与学习式修正；teacher 为源会话局部代码教师及其蒸馏学生。运行标识 `20261201_sub87737672_g5_teacher` 的日期为本轮登记日。独立任务键 position5、rotation5、brightness4 表示位置五类、旋转五类、亮度四类。方法 A Frozen、B Moments、C G5、D KDstudent、E-step、E-label，分别为冻结底座、前缀矩校正、G5、代码教师蒸馏、学生步数匹配、学生加教师梯度标签曝光匹配。未复用任何旧任务已训练权重。

发布数据 V 统一乘 1e6 成 µV。31 通道及其顺序、150 点/200Hz/[0,750)ms不变。标准差以 trial 和时间轴的总体标准差计算，float64计算后转float32，最低0.001 µV（1nV），不采用计数数据“置1”规则。触发次数及均值/标准差落盘。不增加过滤、重参考、基线操作。单个 trial 是预测及关联单位，单被试不是独立人群样本，session 不是被试。

源日每场在原train全部条件中按onset_sample、trial_uid排序取16前缀；目标场在全部合格trial中先取16，完全不看条件。源配对test/validation必须在前缀后；原test全量额外Frozen单列。每场前缀独立，参考物理前缀为最早源session，任务权重独立。原角色保持，另记录评分资格。F/L/S按原train后缀时间排序50%/20%/余数且向下取整。F：公共训练、其尺度、G5、教师拟码；L：教师局部选择；S：学生CE和软目标；原validation：checkpoint和λ；test/目标标签：封存后评分。教师F每类≥2、L每类≥1、S非空；不合格场保留F和学生S CE。

## 模型与固定预算

公共分类器 ReachingGRUEncoder：31→64 Linear+SiLU，单层单向GRU64，64→16逐时潜变量，最后一个时间点→线性K类头。无dropout/BatchNorm；每trial重置隐藏状态。query_length=150，context_burnin=0。G5 α=1，参考与当前各用自身矩后重新计算冻结GRU完整150点；TCN逐trial padding和编码后跨trial/时间平均，绝不跨trial卷积。相对qx/qz分别为delta与abs(delta)共64维；2*C+2=64维显式矩输入全部置0；192→32 SiLU→11码头。通道增益/偏置/秩8混合、64×31输入修正及192×64 GRU W_ih修正。每个独立基方向秩8，共享11码；多方向之和不保证秩8。头部普通Linear初始化沿用G5替换头行为。仅缓存冻结EEG/GRU特征；所有可训练上下文embedding每步重新计算。

seed=0/1/2。固定trial batch=32。公共Adam lr=.001 wd=0，600步；G5 AdamW lr=.001 wd=.0001，400步；学生每λ AdamW相同设置400步；均在0、20、…、最大步检查，原validation合并trial CE最小，严格并列保留最早，执行全预算无早停。公共全F池循环打乱，G5/学生先会话平衡循环再该场trial循环，填满batch时允许重复并计曝光。梯度范数裁剪1。G5与学生算子正则系数.0001，含当前/参考源尺度等效算子偏差、对角和混合罚；31通道归一化，投影/GRU修正按底座权重平方范数归一。无额外源目标损失或参数搜索。

教师每场从native码与zero码各Adam lr=.03训练80步，batch32、code平方均值系数.0001、clip1；两初始化共用同一F batch计划，均执行完整80步。候选0、10、…、80按该场L CE选最小；并列先早步，再native、zero顺序。S软概率一次离线生成并detached，T=2。学生CE为batch均值，KL为每trial各类KL和再batch均值，乘T²；不合格场KL=0。λ仅0.1/1；每候选每seed先选validation最佳checkpoint，再按三个seed该CE等权均值选一个任务级λ，并列较小λ。全任务同预算和规则。

无蒸馏轨迹从同一G5模型、空AdamW状态开始，真实S batch、正则及优化设置与D完全一致。E-step取该seed D选定步；E-label取D选定步 + 合格教师场数×2×80。每步均32个真实标签曝光，故可精确匹配D所保留学生CE+两种教师完整拟码曝光；不把被选教师步数代替实际80。E两点不经validation选择；同一轨迹最多400+480=880步。公共/G5共享成本、两λ实际完整搜索、教师L评估、原validation、S软推理另列；曝光匹配不等于总计算或选模成本匹配。

## 锁定、预测和统计

源位置工程检查不计正式结果；检查标签映射、UID、维度、trial状态重置、梯度、冻结、loss下降、源零码logits。训练完成锁定全部三任务模型/λ/校验值。零码等价预定atol=2e-5、rtol=1e-5，记录最大logit误差，源日及全部目标盲query检查。

独立盲进程只读取EEG、匿名UID/场边界、顺序、索引及已冻结权重/源统计。Python文件访问审计禁止原始包、private和source标签目录。每场仅16前缀算矩/码一次，后缀固定，目标梯度0；全部后缀对三个任务/六方法/三seed预测，不按条件筛选。全部盲文件SHA256封存后评分端才读取条件及历史EEGNet。按原trial_uid关联，自动核验所有方法seed UID集合与任务数量。

日内先合并trial再算Accuracy、全部K类平均recall的BA、Macro-F1。主结果为两个目标日BA等权平均；另列目标trial池化。session缺类时缺失recall/全类BA/Macro-F1为NA，Accuracy保留；trial仍进入日汇总。逐seed指标及配对差先算再均值/样本SD(ddof1)，不平均概率作集成。差值B-A、C-B、D-C、D-E-step、D-E-label，单位pp；源下降=源配对Frozen−对应目标日Frozen，可为负。种子SD只刻画训练随机性，本轮不做bootstrap或显著性检验；两个日期不足以建立人群或跨日期置信区间。历史EEGNet仅评分核验，非调参目标。

## 解释和复现

前缀事件锁定EEG的统计及上下文可能反映条件组成，不能把方法收益指认为特定生理漂移。这里只有该被试两个目标日期的观测结果，不作神经动力学或稳定流形结论。低维潜变量是网络结构，不是经几何/动力学检验的发现。

运行：`./run.sh -m src.scripts.viseeg_session_classification.run prepare|smoke|lock|train|blind|score|report|verify --device cuda:0`。prepare/smoke在正式训练前；lock在训练前；train完成所有任务；blind全封存后score；report和verify最后执行。CPU检查用--device cpu。每20步恢复模型/优化器和日志；确定batch计划、无随机层、已执行尝试事件记录支持复核。完成阶段验证哈希并复用，不重复训练。
'''
    target=report/'PLAN.md'
    if target.exists():assert target.read_text()==plantext
    else:target.write_text(plantext)
    training_files=['common.py','data.py','model.py','engine.py']
    paths=[Path(__file__).parent/f for f in training_files]
    lock=dict(created=now(),config_sha256=digest(out/'config.json'),plan_sha256=digest(target),source_files={str(p.relative_to(ROOT)):digest(p) for p in paths})
    if (out/'TRAINING_LOCK.json').exists():
        old=read(out/'TRAINING_LOCK.json');assert all(old[k]==lock[k] for k in ('config_sha256','plan_sha256','source_files'))
    else:write(out/'TRAINING_LOCK.json',lock)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','lock','train','blind','score','report','verify']);parser.add_argument('--device',default='cpu');parser.add_argument('--config',default=str(DEFAULT_CONFIG));args=parser.parse_args()
    c,out,report=setup(args.config);torch.set_num_threads(2);seed_all(0);device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(.1,device)
    if args.stage=='prepare':
        from .data import prepare
        prepare(c,out)
    elif args.stage=='smoke':
        from .engine import smoke
        smoke(c,out,device)
    elif args.stage=='lock':plan(c,out,report)
    elif args.stage=='train':
        lock=read(out/'TRAINING_LOCK.json')
        assert digest(out/'config.json')==lock['config_sha256'] and digest(report/'PLAN.md')==lock['plan_sha256']
        for f,h in lock['source_files'].items():assert digest(ROOT/f)==h
        from .engine import train_task
        import platform, sklearn
        write(out/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,platform=platform.platform(),cuda=torch.version.cuda,device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',threads=2,TF32=False,cudnn_deterministic=True,started=now()))
        models=[]
        for task in c['tasks']:models.extend(train_task(c,out,task,device))
        arrays={}
        for task in c['tasks']:
            norm=read(out/'source'/f'{task}_normalization.json');arrays[task+'_mean']=np.array(norm['mean_uv'],dtype='float32');arrays[task+'_std']=np.array(norm['std_uv'],dtype='float32')
        np.savez(out/'blind_input/deployment_normalization.npz',**arrays)
        write(out/'MODEL_LOCK.json',dict(locked_at=now(),training_lock_sha256=digest(out/'TRAINING_LOCK.json'),models=models,all_tasks_fixed_before_blind_prediction=True))
    elif args.stage=='blind':
        from .blind import predict
        predict(c,out,device)
    elif args.stage=='score':
        from .score import score
        score(c,out,report)
    elif args.stage=='report':
        from .report import report_all
        report_all(c,out,report)
    elif args.stage=='verify':
        from .score import verify
        verify(c,out,report)

if __name__=='__main__':main()
