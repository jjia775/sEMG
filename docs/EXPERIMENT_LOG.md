# 实验日志

## 2026-08-26：项目初始化与数据审计启动

- 建立任务清单、实验方案和阶段报告结构。
- 确认原始数据位于`Data/Bipolar`，原始文件保持只读。
- 已知需要重点审计的问题：P00预实验、P03R缺失/重复、P11R文件名错误。
- 当前工作：运行全量文件审计并生成冻结清单候选版本。

### 自动审计运行结果

- 成功读取957个HDF5文件，文件名解析错误为0。
- 所有文件的主信号数据集均为`RawData/Samples`。
- 所有文件均为4通道`float32`，没有NaN、Inf或恒定通道。
- 样本数范围为48,816–65,136；时长范围为40.68–54.28秒，中位数50.72秒。
- 发现42个自动标签修正：30个P11R参与者编号冲突，12个`cubiod`拼写修正。
- P03R缺少5个条件，另有2个条件各重复两次。
- 发现2个显著时长异常文件，分别为40.68秒和54.28秒。
- 候选清单SHA-256：`fc3491f0e641c6423dec0cb59762df4af6aea4e859813da953e6273c38e7d463`。

### 当前决定

- P00继续保留在全量审计清单中，但标记为预实验，主分析将排除。
- 文件夹参与者编号与文件名冲突时，候选修正值使用文件夹编号；P11R仍需人工确认。
- 不自动删除P03R重复记录；等待后续信号质量比较。

## 2026-08-26：缺失数据复核

- 正式实验理论条件数为900。
- 现有正式HDF5文件897个，其中包含2个额外重复文件。
- 去重后共有895个唯一条件，真正缺失5个，完整率99.44%。
- 5个缺失条件全部来自P03右手。
- 确认移除P03R两份较晚重复记录不会新增缺失条件。
- 新增`docs/reports/missing_data_report.md`记录完整明细和建模影响。

## 2026-08-26：时长异常文件处理决定

- 用户确认P04L `cuboid_70_CYL`（54.28秒）属于录制问题。
- 用户确认P05L `sphere_70_SPH`（40.68秒）属于录制问题。
- 两个文件均设置为`include_main=false`和`include_sensitivity=false`。
- 原始HDF5不删除，决定写入`configs/data_decisions.json`。

## 2026-08-26：P03R重复记录处理决定

- 用户确认P03R两组重复条件采用较早记录作为主分析版本。
- `cuboid_50_SPH`的22:48:41记录设置为`include_main=false`。
- `cuboid_70_SPH`的22:45:46记录设置为`include_main=false`。
- 两份较晚记录保留为`include_sensitivity=true`，不删除原始文件。

## 2026-08-27：P11R标签确认与清单冻结

- 用户确认`Data/Bipolar/P11/P11R`中的30个文件属于P11右手。
- 文件名中的P10编号确认是保存时的命名错误。
- 原始文件不改名；分析标签使用`participant_corrected=P11`和`hand_corrected=R`。
- 确认规则写入`configs/data_decisions.json`，并生成冻结清单。

## 2026-08-27：第二阶段全量信号QC

- 核验HDF5单位uV、采样率1200 Hz、通道EDC/FCR/FDS/FCU和无保存滤波。
- 实现20–450 Hz零相位带通及50–400 Hz谐波陷波。
- 首轮固定Q=30结果显示低频残余和高频带宽不均衡，主方案改为每个谐波固定4 Hz带宽。
- 全量处理893个主分析文件：883 pass、10 warning、0 exclude。
- 8个警告为残余工频，2个为弱抓握/休息分离；暂不自动排除。
- 输出`artifacts/signal_qc/file_qc.csv`和`qc_summary.json`。
- 生成3张代表性滤波前后PSD图并完成视觉检查。
- 核心滤波自动化测试2/2通过。

### 陷波带宽参数说明与最终决定

- 陷波器参数满足`Q = f0 / BW`，其中`f0`为陷波中心频率，`BW`为陷波带宽。
- 如果所有谐波固定使用Q=30，则50 Hz处带宽仅约1.67 Hz，而400 Hz处带宽约13.33 Hz。这会导致低频对工频漂移覆盖不足、高频又删除过宽的肌电频带。
- 主方案因此采用每个谐波固定4 Hz带宽：50 Hz处Q=12.5，100 Hz处Q=25，200 Hz处Q=50，400 Hz处Q=100。
- 固定4 Hz表示在每个谐波中心附近抑制约4 Hz的频带，例如50 Hz附近约48–52 Hz、100 Hz附近约98–102 Hz。
- 固定Q=30不再作为主方案，但保留为后续滤波敏感性对照。

### 第二阶段完成结论

- 893个主分析文件全部完成统一预处理和文件级QC。
- 883个文件通过，10个文件进入警告复核队列，0个文件自动排除。
- 第二阶段验收通过；下一步进入协议分段、实际动作边界校正和稳定抓握区提取。

## 2026-08-27：第三阶段分段、窗口与特征

### 分段实现与校准

- 按每文件5个“5秒休息+5秒抓握”周期建立标称边界。
- 使用100 ms RMS包络和100 ms平滑校正实际动作边界，阈值为局部休息与抓握参考差值的30%，持续时间至少150 ms。
- 真实数据20文件烟雾测试最初显示第5周期普遍缺少可验证的松手后休息段；该情况改记为`protocol_end_fallback`，不作为异常误报。
- 极端分段图显示自动边界可能超出标称抓握范围，因此主稳定区冻结为“检测稳定区与标称稳定区的交集”，防止相邻休息段泄漏。
- 全量893文件生成4465/4465个周期：4345 pass、120 warning、0 invalid/exclude。
- 警告包括92次终点未检测、24次弱抓握/休息分离、7次稳定区短于2.5秒、5次起点偏差超过1.5秒和1次起点回退；原因可重叠。
- 稳定区时长中位数3.7375秒，范围2.0083–4.0000秒。
- 诊断图核验正常、终点回退、最短稳定区和最弱活动分离四类示例，4/4状态与可视信号一致；警告周期保留并传递，不自动删除。

### 窗口与特征

- 主配置为500 ms窗口、250 ms步长；另建立250 ms和1000 ms的50%重叠敏感性配置。
- 对每个窗口提取80个时域、频域、频带、通道比例和通道对特征。
- 全量生成59,299个窗口，其中57,723个来自pass周期，1,576个继承warning状态。
- 每周期产生7–15个窗口，中位数13个。
- 完整性验证通过：59,299个窗口ID唯一，覆盖893文件、4465周期和P01–P15；没有窗口越界、长度错误、NaN、Inf或非数值特征。
- 第三阶段完成；下一步建立参与者级LOSO外层划分和训练参与者内部GroupKFold。

### 报告术语说明修订

- 按用户审查要求，第三阶段报告保持原有简洁结构。
- 不在正文逐项展开解释，仅在报告底部增加本阶段术语简表。
- LOSO、GroupKFold等下一阶段术语不在第三阶段报告中展开，将放入下一阶段报告。

## 2026-08-27：第四阶段参与者独立验证与抓握基线

- 安装并固定`scikit-learn 1.9.0`建模依赖，项目要求记录为`scikit-learn>=1.6,<2`。
- 冻结随机种子`20260827`和抓握二分类配置：仅cuboid/cylinder，预测CYL与SPH，纳入pass和warning周期。
- 建立15折外层LOSO；每折完整保留1名参与者测试，其余14名参与者训练。
- 每个外层训练集内部使用5折GroupKFold，按参与者分组，依据文件级Balanced Accuracy选择参数。
- 填补、标准化和`f_classif`特征选择均放入训练折Pipeline。
- 完成多数类、LDA、Logistic Regression和Linear SVM四个基线。
- 抓握任务包含47,485个窗口、3,570个周期、714份文件和15名参与者。
- 输出189,940条窗口预测、14,280条周期预测、2,856条文件预测和180条参与者指标。
- 完整性验证通过：外层/内层参与者泄漏均为0，预测ID无重复，四个模型覆盖完整。
- 文件级参与者平均Balanced Accuracy：多数类0.500、LDA 0.656、Logistic Regression 0.663、Linear SVM 0.660。
- Logistic Regression文件级Balanced Accuracy的参与者Bootstrap 95%区间为0.612–0.719；P09最高0.917，P14为0.500，显示明显个体差异。
- 新增第四阶段报告、参与者结果图、汇总层级图、文件级混淆矩阵和验证JSON。

## 2026-08-27：第五阶段抓握高级模型

- 在与第四阶段相同的47,485个窗口、3,570个周期、714份文件和15名参与者上训练RBF-SVM、Extra Trees和Hist Gradient Boosting。
- 继续使用15折外层LOSO、训练参与者内部5折GroupKFold和文件级Balanced Accuracy选参。
- RBF-SVM每个训练参与者、每个类别最多确定性均匀抽取250个窗口；内部验证和外层测试使用全部样本。两个树模型使用全部训练窗口。
- 完整性校验通过：15个唯一测试参与者，内外层参与者泄漏为0；142,455条窗口预测、10,710条周期预测和2,142条文件预测覆盖完整且ID无重复。
- 文件级参与者平均Balanced Accuracy：RBF-SVM 0.668、Extra Trees 0.679、Hist Gradient Boosting 0.675。
- Extra Trees相对最佳线性基线Logistic Regression提高0.016，但参与者Bootstrap 95%区间大幅重叠，暂不作确定性优胜结论。
- P03、P11和P14仍接近机会水平，提示后续应优先分析参与者差异和稳健性，而不是继续无约束增加模型复杂度。
- 新增第五阶段报告、高级模型参与者曲线、聚合层级图、文件级混淆矩阵和验证JSON。

### 第五阶段直观参考图

- 新增7模型总体比较图，统一展示文件级Balanced Accuracy均值和参与者Bootstrap 95%区间。
- 新增6个学习模型×15名测试参与者热力图；单元格直接标数值，并用边框标出每名参与者表现最好的模型。
- 两张图分别用于回答“整体哪个模型更好”和“模型在哪些参与者上成功或失败”。

## 2026-08-30：Shape分类12 train / 3 test统一grouped benchmark

- 数据为534个`SPH`文件、15名参与者、三类shape。
- 外层评估为5 folds；每折12名参与者训练、3名参与者测试；seed为`20260830`；所有参与者测试一次。
- 所有经典模型、CNN和集成使用相同文件、真实标签和外层fold；CNN epoch仅由训练参与者内部验证选择，并在全部12名训练参与者上重新训练。
- 最佳经典单模型：HistGradientBoosting Accuracy 41.39%；Logistic Regression Macro-F1 40.77%。
- 最佳单模型：Size-specific MixUp CNN，Accuracy 43.07%，Macro-F1 42.18%，Balanced Accuracy 42.98%。
- 最佳总体：Size-specific CNN + MixUp CNN + Extra Trees等权概率集成，Accuracy 43.82%，Macro-F1 42.82%，Balanced Accuracy 43.74%。
- 对比原LOSO最佳总体：Accuracy -2.06 pp，Macro-F1 -2.52 pp，Balanced Accuracy -2.09 pp。
- 结论：本次冻结的12/3 grouped协议没有超过LOSO；size-specific、MixUp和经典/CNN概率互补仍然有效，但主要误差来自参与者域偏移及圆柱类召回不足。
- 完整报告：`docs/reports/phase_15_shape_grouped_12_train_3_test.md`。

## 2026-08-30：Shape替代模型MiniROCKET（统一参与者级80%/20%）

- 使用与既有模型完全相同的534个`SPH`文件和冻结5 folds，每折12人训练、3人测试。
- 5,000核MiniROCKET共享/size-specific版本Accuracy均为44.19%；Macro-F1分别为43.44%和43.99%。
- Size-specific MiniROCKET超过原最佳单模型MixUp CNN的43.07% Accuracy和42.18% Macro-F1。
- MiniROCKET size-specific + MixUp CNN + Extra Trees等权集成达到Accuracy 44.38%、Macro-F1 44.02%、Balanced Accuracy 44.33%，更新零校准最佳结果。
- 轻量TCN＋size-specific MixUp为Accuracy 41.76%、Macro-F1 40.24%、Balanced Accuracy 41.70%，低于基准，不纳入最终候选。
- sEMG版EEGNet＋size-specific MixUp为Accuracy 43.07%、Macro-F1 42.40%、Balanced Accuracy 42.99%；单模型提升不足，保留预测供集成检查。
- 共享shape主头＋尺寸低秩残差CNN为Accuracy 42.13%、Macro-F1 40.34%、Balanced Accuracy 42.00%，cylinder recall仅18.75%，淘汰。
- size-specific MiniROCKET三个训练种子的Accuracy为44.19%/46.25%/44.38%，均值44.94%±0.93%；Macro-F1均值44.81%±0.96%。最高种子仅作为观测上限，不按测试结果挑选部署种子。
- 最终使用三个MiniROCKET种子、MixUp CNN和Extra Trees五成员等权融合：Accuracy 44.57%、Macro-F1 44.40%、Balanced Accuracy 44.53%。相对原最佳总体提高0.75/1.58/0.80个百分点。
- 最终类别召回为cuboid 41.90%、cylinder 38.07%、sphere 53.63%；提升主要来自cylinder召回改善。
- 统一比较审计验证28个结果均为同一534文件、15名参与者、5个固定12人训练/3人测试fold；没有使用15折LOSO或窗口级随机划分。

## 2026-08-31：Shape单CNN知识蒸馏、InceptionTime与SWA

- 继续固定相同534文件和5个参与者级12/3 folds；Teacher、归一化、温度和epoch选择均不接触外层测试参与者。
- 三个MiniROCKET种子＋MixUp CNN＋Extra Trees五成员Teacher蒸馏到单CNN：Accuracy 41.39%、Macro-F1 39.79%、BAcc 41.27%，低于原MixUp CNN。
- InceptionTime多尺度CNN：Accuracy 40.82%、Macro-F1 40.63%、BAcc 40.77%；Fold 1提升但未跨参与者组复现。
- 蒸馏CNN＋SWA单权重：Accuracy 43.07%、Macro-F1 42.46%、BAcc 43.03%；相对原MixUp CNN的Macro-F1 +0.28个百分点、Accuracy不变。
- 结论：SWA略微改善类别平衡，但本轮没有显著提高单CNN Accuracy；扩大网络容量和窗口级蒸馏均未解决跨参与者域偏移。
- 完整记录：`docs/reports/phase_17_shape_single_cnn_optimization.md`。

## 2026-08-31：Shape CNN训练充分性与原模型SWA

- 固定相同Size-specific MixUp CNN、534文件和5个参与者级12/3 folds，运行120 epochs Cosine训练和第80–120 epoch SWA。
- 首种子SWA为Accuracy 43.82%、Macro-F1 43.22%，超过扩展门槛；随后完成种子20260830/31/32稳定性复跑。
- 三种子Cosine均值为Accuracy 42.95%±0.71%、Macro-F1 42.27%±0.77%；SWA均值为42.57%±1.07%/42.04%±1.13%。
- 内部最佳epoch范围11–103，表明部分旧fold早停偏早；但第120 epoch训练文件Macro-F1为0.991–1.000，而验证仅约0.37–0.47。
- 结论：延长训练主要增加训练参与者过拟合，没有稳定提高新参与者准确率；不保留长训练/SWA作为稳定新单CNN。
- 完整记录：`docs/reports/phase_18_shape_cnn_training_sufficiency.md`。

## 2026-08-31：Shape CNN多组内部验证与Participant GroupDRO

- 外层继续使用固定5个参与者级12/3 folds和相同534个`SPH`文件；没有使用15折LOSO或窗口随机划分。
- 将12名外层训练参与者分成3个内部验证fold，以`mean Macro-F1 - 0.25×std`选epoch。仅改变选模后Accuracy 39.51%、Macro-F1 37.44%，不保留。
- Participant GroupDRO对训练参与者组损失动态加权，并保留同尺寸MixUp；首种子达到Accuracy 45.51%、Macro-F1 45.39%，随后完成三个随机种子。
- 三种子均值为Accuracy 44.38%±1.00%、Macro-F1 44.10%±0.97%、BAcc 44.35%±1.00%，相对原MixUp CNN提高1.31/1.92/1.37个百分点。
- cylinder recall三种子均值为38.26%，相对原CNN的26.70%提高11.55个百分点；cuboid和sphere分别下降3.54和3.91个百分点。
- 新增4个候选均通过相同534文件、15名参与者和5个fold审计，统一比较总数增至41。
- GroupDRO作为稳定单CNN训练方法保留；详细记录：`docs/reports/phase_19_shape_cnn_multigroup_groupdro.md`。

## 2026-09-01：Shape GroupDRO预测分布诊断

- 生成固定种子单CNN和三种子概率平均的混淆矩阵、predict-vs-true spread、正确类别概率分布与Q–Q图。
- 三种子概率平均Accuracy 44.76%、Macro-F1 44.55%；sphere recall 52.51%，cylinder recall 38.07%。
- 三类原始正确类别概率均拒绝正态；logit后仅sphere近似正态。正态性不是softmax分类的必要假设。
- cuboid/cylinder/sphere one-vs-rest概率AUC为0.604/0.588/0.672，说明cylinder分数重叠最严重。
- shape没有自然数值顺序，因此不将0/1/2编码的散点图解释为线性回归。完整记录见`docs/reports/phase_20_shape_groupdro_confusion_distribution.md`。

## 2026-08-29至2026-08-30：Shape CNN下一轮优化

- 完成参与者内文件级5折80/20诊断。共享size embedding CNN在534文件达到Accuracy 0.5655、Macro-F1 0.5664、Balanced Accuracy 0.5652；证明个体数据有价值，但个体内可分性仍有限。
- 完成严格LOSO 1/2/3-shot校准。直接微调存在负迁移；3-shot余弦原型优于微调，初始完整结果约46% Accuracy。
- 原始波形+STFT双分支P01–P03为0.3799/0.4221，未超过基线；同文件窗口自监督预训练为0.3794/0.4099；feature-space MixStyle为0.3336/0.3843，均按停止规则不扩展。
- 固定每名参与者9份校准文件，对3-shot原型执行三个完整训练种子。Accuracy为0.4586/0.4787/0.4687，均值0.4687、总体标准差0.0082。
- 在相同399份非校准文件上，零校准三模型集成为0.4687，三原型种子平均为0.4737；四成员等权融合达到Accuracy 0.5013、Macro-F1 0.4981、Balanced Accuracy 0.5008。
- 最终区分两种部署结论：零校准使用534文件Accuracy 0.4588的原三模型集成；允许每类3份校准文件时使用四成员融合，剩余399文件Accuracy 0.5013。
