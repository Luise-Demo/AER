# AER 跨动物研究：预登记 v1，2026-10-12

本文件在本轮 outer-test 预测与行为评分之前登记。旧报告已阅读；所有本地数据均标为 previously exposed / 未能证明从未暴露，不称新确认集。只研究 current 二维 finger velocity。AER 与其所有基础模型均不得有 future loss、teacher future、显式 F 或历史 D/F 权重。NoMAD 保留 LFADS 算法，仅比较行为预测。

## 锁与执行闸门

协议锁保存问题、规则、候选配置及 QC 规则；训练合同在合成/许可训练数据 GPU pilot、外部可行性审查和完整矩阵资源估计之后单独锁定；最终模型锁在所有方向的模型选择完成后形成。任何评分必须验证最终模型锁。尚未实现/不兼容的方法不能进入排名。不得制造训练锁、GPU pilot 或完成状态。技术修复以追加修订记录说明原因、受影响任务及重跑范围；结果可见后的设计变化另列探索性。

## 数据、QC 和身份

以 MAT 文件名身份/日期和原始 channel metadata 建立 manifest；M1 001–096 固定顺序只是每只动物输入槽位。沿用合并同电极所有 unit、去除完全重复 timestamp 的事件规则。核验官方 MD5/size 并记录本轮 SHA256；文件完整性、神经有限/有序、behavior 可评分性独立记录。零/低方差保留。无行为运动强度、预测性能或标签选通道/旋转/配准。

事前纳入：完整 MAT、96 唯一 M1 metadata、时间严格递增、原始 unit 时间戳有限且非降序、finger 坐标有限、记录不少于181秒。缺失段不拼接：时间 gap >8ms 的文件暂标 incompatible_pending_segment_support，不作为模型性能差，也不静默丢弃。静默电极保留，std<1e-8 时神经尺度为1。未定义 R² 留 null 并标记，RMSE仍报告；主配对仅使用两方法均可评分的会话，列出分母和全部缺失原因。

原始 t 的起点定义行为/神经网格相位。主输入 count=[t−28ms,t]，每4ms一端点，窗口100端点，实际神经支持424ms。当前标签是v(t+50ms)。先以4ms固定行为网格线性插值 finger 位置（原(z,−x,−y)cm的后两列乘−10转mm），中心差分除以秒，再线性插值速度到目标时点；不平滑、不外推。每个标签的原始位置插值邻点支持随预测保存，不以固定“未来15 bins”代替。

20ms统一协议候选是(t−20ms,t]非重叠计数、20端点有限历史，总原始支持400ms，行为仍用4ms固定网格。边界比较对计数 timestamp 以1ns整数刻度处理（仅20ms候选），防止浮点舍入重复归属。所有延迟、平滑、滤波、readout状态一起计入400ms；未验证完整链之前不声称20ms兼容。

## Context 和状态

主条件 first60s，敏感性 first30s；本轮不纳入5/15/120s无标签曲线，减少搜索。两者共同 query 在 first60s 之后加完整神经/行为支持隔离，每20ms评价一次。每4s一个context chunk，最后短段保留；每段剔除 count lookback 不完整端点。C.2 主语义：GRU 在该段剩余 counts 内连续运行，从 history_bins−1 起提取 latent；chunk 间 reset，不预计算整段 target train 表征。qx/qz的对称局部卷积仅在许可完整context内运行，不用于query未来神经数据。

query 各自以零状态处理有限窗口，无跨 query hidden carry。AER不做目标梯度更新，无标签早停数据为0秒。只校准moments的gate固定1。同checkpoint固定gate也取1。静态moments重训模型学习一个全局gate和11维全局code；完全静态模型使用source moments、gate=0，无target数据输入。mean-code为同fold/seed/checkpoint下允许训练会话 first60s code 等权均值，donor为字典序最早训练会话；替换代码须重建算子。

适配接口仅有neural chunks、原始区间、时间索引、预算、合同hash。behavior由独立训练/评分函数读取；outer-test评分前验证模型锁。区间读取记录权限和用途。时间戳二分搜索属于索引metadata，不输出预算外counts/表征。QC全文件结构检查结果不作为模型统计输入。缓存身份包括时间区间、预处理、normalization来源、checkpoint、数据与代码hash。

## 四条轨道

A：按动物分层、按日期分组的固定seed五折。每动物日期随机打散分成5桶，fold k的test=k、validation=(k+1)%5，其余train；同日全部同组，每日期test恰一次。Loco10日期时为6/2/2。各折最早训练日期、字典序首会话重新训练current M3，再冻结并用允许训练会话训练AER/E1/两静态模型。无适配、moments和同checkpoint干预都是推断变体。普通multi-session GRU用两阶段标签集合的并集，报告其额外/重复曝光。

A的按日期向后敏感性：Loco最早5日期train、中间2日期validation、最后3日期test；Indy最早60%/随后20%/最后20%日期。三seed，同模型方法，不重复做全部代码干预。模型不得从其他fold验证分数反向选架构。

B：双向各自独立source-only选择，source最晚20%日期validation，其余train；全部另一动物为target。natural 使用自然全部许可源训练会话的前300s；matched用日期顺序+固定seed无放回抽6个训练会话、2个验证会话，每会话相同300s上限、更新次数相同；重复子集仅1次。自然与匹配同时列会话数、唯一标签秒数、采样曝光和更新数。两方向模型均锁定后才输出Loco同会话监督Ridge/GRU及少样本诊断。

监督诊断预算5/30/60s包含前80%拟合、后20%验证，按完整原始支持留隔离；共同query在60s之后。readout-only、input-low-rank-only、both三个路径全部预登记；无标签模型也在此共同query评分。标为few-shot supervised，不能混入无标签排名或用以改选B。Loco同会话Ridge/GRU按时间前60%/20%/20%隔离，不称数学上界。

C：所有五折预先纳入。各自multi-session current预训练→冻结base→AER。Indy/Loco specialist、完全共享joint、动物专属输入+共享主体次要joint各有无/有AER。按动物均衡，再按会话、连续块抽样，每序列重置。specialist各6会话×300s；fixed-total joint每动物3会话×300s，总更新与一个specialist相同；fixed-per-animal joint每动物6会话×300s、总更新为specialist两倍。base及adapter阶段分别匹配，固定步数，不以epoch声称匹配。无容量搜索；当前64/64/16固定容量的结论不能判定容量敏感性。比较一个joint和两个specialist的参数/存储/训练总成本。

D：仅Indy。native reproduction check、unified retraining和native-time sensitivity分开；单源所有拟合/选择来自相同source隔离时间块；多源用相同训练会话/验证权限。SNN/no-MPA和LFADS/no-NoMAD保留。AER source-only另名。MPA/NoMAD多源扩展另名。native数据集/标签/支持差異不能用于同表公平排名。外部模型搜索和目标步数需在原生可行性审查后写入独立训练锁，之前不得正式评分。

## 训练与资源候选

seed=0/1/2，current GRU/M3=96→64→GRU64→16→linear2；AER6 rank8、12outputs、shared11code，qx/qz/head宽32；E1 rank8/6outputs。只候选lr=.001、AdamW wd=.0001、clip1，base2000/adapter1000更新、batch192；每100更新按本折允许validation会话等权R²选checkpoint，平手选最早，无早停，不汇总其他折选型。静态模型独立重训。identity/trust/diagonal/mixing正则各.0001，只有current行为MSE。

正式GPU训练/批量推断必须tmux，空闲规则：GPU utilization≤5%、used memory<1024MiB、无compute进程；不抢占。无空闲每1800s检查，运行中每3600s。试运行只合成或该任务许可train数据；记录GPU UUID、峰值显存、wallclock、文件量及磁盘。总上限96 GPU小时/120GiB，base≤400、shared adapter≤650、target gradient fits≤4000、prediction files≤40000；pilot若估计超上限，在任何outer评分前登记缩减次要项，主问题不能静默删除。最终矩阵以合同去重，无适配和干预不重复算base fits。

## 统计估计和判定

主指标每session逐维R²算术均值，R²=1−SSE/SST，零SST不强制有限。同步保存逐维、variance-weighted R²、RMSE mm/s、target variance、负R²比例及N；全部由同一保存预测、真值和时间索引float64重算。先在会话内平均3seed及同类型context重复，30与60s不混平均。

主总体效应session等权；日期等权为敏感性。每动物独立，按日期整簇bootstrap10000次95%CI；配对检验日期簇整体随机符号（≤20日期枚举，否则固定seed100000次），Holm族内校正。CI和校正检验均满足才称统计支持的改善；相对改善且绝对均值R²≤0不称成功解码。

固定主问题族：A复现12比较（两动物×AER减frozen/moments/E1/static-moments/static-none/multi-GRU）；B迁移8比较（两方向×两source预算×AER减frozen/moments）；C非劣效8比较（两动物×两预算×有/无AER的shared-joint−specialist）；D统一协议8比较（单/多源×30/60s×AER减MPA/NoMAD）。A代码依赖诊断为描述性次要族，报告固定code×gate交互，不把下降相加成百分比；B少样本、C动物输入次要模型及AER增量交互、D原生时间敏感性独立描述，不挑最有利检验。

C使用Bonferroni单侧日期簇bootstrap置信下界，族大小固定8，分位点=.05/8。下界>−.01才支持实用非劣效；跨界=insufficient evidence；附.005/.02界敏感性，不能由p>.05声称无损失。若缺失模型，保留族大小并报告缺失，不缩小校正以追求显著。

每问题用supported / partially supported / not supported / insufficient evidence；没有预测就是insufficient evidence，不是科学负结果。日期之间依赖、CV训练重叠、旧开发信息和仅两动物限制均保留；不把fold/seed/window视为独立动物。第三动物与新采集数据才可验证动物总体外推与独立确认性。

## 必需成本与完成条件

每模型记录唯一label原始支持并集秒数、抽样曝光、更新数、两阶段成本、共享参数/目标更新参数/生成code维度、context秒数/适配时延、batch1推断resident及含传输计时、GPU显存/存储。SNN GPU成本不等于神经形态能耗。

验收必须核对锁、manifest、完整运行矩阵与退出码、checkpoint、适配参数、预测和真实索引、独立重算、统计机器表、图及七问报告。状态区分completed / failed / incompatible / insufficient_evidence / not_run / blocked。准备工作完成不代表正式研究完成。
