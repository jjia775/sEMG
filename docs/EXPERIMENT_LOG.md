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

## 2026-09-01：Size连续回归统一参与者级五折

- 使用与shape统一比较完全相同的534个`SPH`文件、35,376个500 ms窗口和固定5个12人训练/3人测试fold。
- 完成Ridge、ElasticNet、Linear SVR、Extra Trees和Hist Gradient Boosting五个经典回归基线；ElasticNet连续误差最佳，MAE 12.72 mm、RMSE 15.37 mm。
- 完成5,000核MiniROCKET+Ridge；MAE 13.11 mm，±10 mm命中率45.88%，为当前最高。
- 完成普通Huber CNN和Huber+CORAL CNN；CORAL将MAE从13.54降至13.10 mm，并将六档Accuracy从21.35%提高到23.78%。
- CNN内部最佳epoch为1–10，不支持“仅因训练次数太少”的解释；跨参与者组差异和预测向中间尺寸收缩仍是主要限制。
- 所有8个候选均覆盖同一534文件和fold 1–5；项目原有21项单元测试通过。
- 完整记录：`docs/SIZE_CNN_DEVELOPMENT_LOG.md`与`docs/reports/phase_21_size_prediction_grouped_12_train_3_test.md`。

## 2026-09-01：Size六档直接分类CNN

- 固定相同534个`SPH`文件和参与者级12人训练/3人测试五折，完成Softmax、CORAL、CE+CORAL+Huber联合模型和联合模型+Participant GroupDRO。
- Softmax Accuracy 23.22%、Macro-F1 19.21%；联合CNN提高到24.16%和22.04%，成为当前六档Accuracy最高的CNN。
- 单独CORAL Accuracy 21.54%，但平均档位误差1.599，优于Softmax的1.753；说明有序损失更偏向减少远距离错误。
- GroupDRO Accuracy 23.60%、Macro-F1 19.97%，未提升，不保留。
- 联合CNN与既有Linear SVR映射Accuracy同为24.16%，但Linear SVR Macro-F1 22.72%、平均档位误差1.272、≤1档比例62.92%，总体最佳仍为Linear SVR映射。
- CORAL正式结果使用标准累计阈值计数解码，并在修正后重新完成epoch选择与五折；初次错误argmax解码未纳入结论。
- 完整记录：`docs/reports/phase_22_size_six_level_classification.md`。

## 2026-09-01：Size小/中/大三档正式重训

- 映射固定为30/40 mm=小、50/60 mm=中、70/80 mm=大，继续使用相同534文件和参与者级五折。
- 三档Softmax CNN Accuracy 43.82%、Macro-F1 42.04%；两阈值Ordinal为44.38%/42.60%。
- CE+Ordinal+Huber联合CNN达到Accuracy 46.25%、Macro-F1 44.92%，相对Softmax提高2.43/2.88个百分点；GroupDRO降至44.38%/41.92%。
- 三档经典模型中Logistic Regression最佳，Accuracy 47.19%、Macro-F1 46.15%，成为新的最佳单模型。
- Logistic+联合CNN等权概率融合Accuracy 47.38%、Macro-F1 45.92%；最高Accuracy略升，但Macro-F1低于Logistic，差异不足以作确定性优胜结论。
- Logistic小/中/大Recall为62.15%/27.93%/51.69%；中等尺寸仍是主要短板。
- 四个CNN、五个经典模型和融合均覆盖相同534文件及fold 1–5；28项测试通过。
- 完整记录：`docs/reports/phase_23_size_three_level_retraining.md`。

## 2026-09-02：Shape GroupDRO第一轮超参数调优

- 固定相同534个`SPH`文件、5个参与者级12/3 folds和训练种子20260830。
- 每个外层训练集内执行3折参与者隔离验证，搜索3个GroupDRO rate和3个MixUp alpha，共9组配置；外部测试参与者不参与选参。
- 嵌套调参Accuracy 44.01%、Macro-F1 43.20%、Balanced Accuracy 43.92%；相对固定参数GroupDRO基线分别下降1.50/2.19/1.57个百分点。
- cylinder recall由42.61%降至27.84%，抵消了cuboid与sphere的改善，是主要退化来源。
- 五折选择结果不一致，内部选择得分对外部Macro-F1没有正向预测证据；说明当前内层样本量不足以支持更细的逐fold超参数选择。
- 未达到继续门槛，按计划取消第二轮学习率/正则化搜索和多种子扩展，继续保留固定参数GroupDRO。
- 完整记录：`docs/reports/phase_24_shape_groupdro_hyperparameter_tuning.md`。

## 2026-09-04：Shape参与者×手独立CNN

- 将每名参与者左右手分开为30个建模任务；每组文件级5折80%/20%，同文件窗口不跨集合，共150次CNN训练。
- 使用size-embedding CNN固定20 epochs；每组只有一个参与者和一只手，因此不使用GroupDRO。
- 总体Accuracy 65.73%、Macro-F1 65.76%、BAcc 65.76%；相对参与者独立但双手合并模型分别提高9.18/9.12/9.23 pp。
- 左手Accuracy 69.14%，右手62.26%；参与者配对提升`p=0.00585`，但左右手差异本身配对`p=0.209`。
- 参与者中11名提高、4名下降；类别Recall为cuboid 56.42%、cylinder 70.45%、sphere 70.39%。
- 结果证明手侧域差异明显，但属于目标参与者和目标手已有80%标注数据的强个性化场景，不代表零校准能力。
- 完整记录：`docs/reports/phase_25_shape_participant_hand_specific_cnn.md`。

## 2026-09-04：Shape参与者×手CNN过拟合审计

- 审计全部534文件、30个参与者×手组合和150个文件级五折模型；没有发现重复测试文件或同文件窗口泄漏。
- 20 epochs首种子训练Accuracy 93.26%、测试65.73%，差距27.53 pp；30组中22组差距超过20 pp。
- 5/20/40/80 epochs测试Accuracy持续由56.37%升至71.16%，说明存在明显容量/小样本过拟合，但20 epochs不是已观察到的训练过度点。
- 20 epochs三种子测试Accuracy为65.73%/67.04%/66.10%，均值66.29%±0.68%；过拟合差距均值26.94%±0.61%。
- 29/30组数据来自同一日、同次佩戴附近；当前结果不能代表跨session性能。
- 完整记录：`docs/reports/phase_26_shape_participant_hand_overfitting_audit.md`。

## 2026-09-04：Shape参与者×手CNN 80 epochs三种子复验

- 冻结80 epochs后补齐种子20260830和20260831，与既有20260829组成三种子复验；所有运行使用相同534文件和同种子对应的文件级五折。
- 测试Accuracy为71.16%/71.54%/71.91%，均值71.54%±0.37%；测试Macro-F1均值71.50%±0.37%。
- 同种子20→80 epochs的Accuracy变化为+5.43/+4.49/+5.81 pp，平均+5.24±0.68 pp；提升具有一致方向。
- 平均训练Accuracy 96.38%，平均训练—测试差距24.84 pp，说明过拟合仍存在；但差距未随训练延长而扩大，20 epochs不是当前个性化协议下的最佳停止点，也没有表现为更安全的泛化设置。
- 当前结果仅验证同人、同手、近似同session的留出文件，跨日期重新佩戴电极后的性能仍未知。

## 2026-09-04：P00原始数据处理与左右手CNN单次测试

- 从`Data/Bipolar/P00`独立建立60文件manifest；P00仍保持pilot身份，不加入正式P01–P15数据集。
- 60个原始文件全部可读且基础质量通过；通道名为空，但逻辑通道5/7/13/15与正式数据完全一致，因此显式映射为EDC/FCR/FDS/FCU。
- 60文件生成300个周期；本次shape任务使用的36个SPH文件、180周期全部pass，共2,501个窗口。
- P00-L单次测试3文件Accuracy 33.33%，P00-R测试4文件Accuracy 75.00%；合并Accuracy 57.14%、Macro-F1 55.56%。
- 两手训练Accuracy均为100%，训练—测试差距明显；单次测试样本过少，下一步如需正式结论应运行完整五折。
- 报告：`docs/reports/phase_28_shape_P00_raw_processing_single_split.md`。

## 2026-09-07：P16＋P17 → P00跨采集会话Shape CNN

- 将P16、P17、P00视为同一人的三个采集session；完整留出P00，只用P16＋P17训练左右手独立CNN。
- 数据检查发现P16目录内还有P16/P17各60文件的嵌套内容副本；通过规范路径manifest排除120个多余副本，未删除用户文件。
- P16/P17规范120文件全部通过QC；shape任务的108个SPH文件全部通过分段。
- 每只手用36个P16＋P17文件训练、18个P00文件测试，80 epochs，size-embedding CNN，运行三个随机种子。
- 合并Accuracy为38.89%/38.89%/30.56%，均值36.11%±4.81%；Macro-F1均值31.50%±2.52%。
- 最佳seed 20260908 Accuracy 38.89%、Macro-F1 34.26%，cylinder Recall仅8.33%。
- 三种子概率平均Accuracy 36.11%、Macro-F1 29.34%，没有改善。
- 结论：未发现能解释低性能的数据损坏；通道幅值跨session漂移明显，且左手过拟合、右手训练不稳定。报告：`docs/reports/phase_29_P16_P17_train_P00_cross_session_shape.md`。

## 2026-09-07：P16＋P17 → P00跨session早停复验

- 添加双向跨sessionepoch选择，使用P16→P17与P17→P16文件级Macro-F1均值；P00不参与选模。
- 最少5 epochs、patience 10、最大80 epochs；三种子左右手最终选择6–18 epochs。
- 三种子Accuracy均值35.19%±1.60%，Macro-F1均值30.02%±1.94%，相对固定80 epochs下降0.93/1.48 pp。
- 平均训练—测试Accuracy差距由46.30 pp降至25.46 pp，但主要因为训练Accuracy降低到60.65%，说明早停偏保守并产生欠拟合。
- 保留早停实现和验证历史，不将当前配置升级为更高准确率方案。报告：`docs/reports/phase_30_P16_P17_cross_session_early_stopping.md`。

## 2026-09-07：P16＋P17 → P00顺序优化测试

- 逐通道Robust Scaling将三种子Accuracy从36.11%±4.81%提升到49.07%±1.60%，是本轮最主要的有效改动。
- Robust＋GroupNorm达到Accuracy 50.00%±2.78%、Macro-F1 41.31%±4.62%，当前按Accuracy最佳。
- session增强40.74%、平衡采样38.89%、小型正则CNN43.52%、CORAL43.52%、P01–P15预训练46.30%，均未保留。
- 经典线性模型为38.89%；MiniROCKET shared稳定47.22%，size-specific Accuracy 45.37%、Macro-F1 43.13%。
- CNN＋MiniROCKET固定1:1融合Accuracy仍为50.00%，Macro-F1轻微提高到42.15%。
- 当前CNN平均Recall为cuboid 19.44%、cylinder 33.33%、sphere 97.22%，准确率提升仍明显偏向sphere。
- 多次查看相同P00结果已产生开发集层面的选择效应；下一次无偏验证应使用新采集session。报告：`docs/reports/phase_31_cross_session_sequential_optimization.md`。

## 2026-09-07：P00＋P16 → P17对称跨session测试

- 冻结Robust＋GroupNorm CNN方案，P00＋P16训练、P17完整测试，左右手独立、80 epochs、三个随机种子。
- Accuracy 58.33%±4.81%，Macro-F1 47.89%±3.49%；单次最高63.89%不替代均值。
- 三种子平均Recall为cuboid 0.00%、cylinder 88.89%、sphere 86.11%；总体提升完全没有解决cuboid。
- 相对P16＋P17→P00的50.00%/41.31%，方向交换提高8.33/6.58 pp，但类别失衡更极端。
- 报告：`docs/reports/phase_32_P00_P16_train_P17_cross_session_shape.md`。

## 2026-09-07：同一参与者三次采集的跨session可视化诊断

- 仅使用P00/P16/P17的108个SPH文件；在500 ms稳定段特征上先按文件取中位数，避免重叠窗口伪重复。
- 控制相同hand×shape×size后，session探针Accuracy为97.22%；shape留一session诊断Accuracy为46.30%。
- 同shape跨session距离是同session跨shape距离的1.40倍，直接支持“session差异大于shape差异”。
- 幅值、通道比例、频谱和时间事件特征均携带明显session信息；简单RMS归一化不足以清除偏移。
- P17-cuboid最近的历史质心是P16-cylinder，此结果与CNN的cuboid失败一致，但不是标签错误的充分证据。
- 报告：`docs/reports/phase_33_P00_P16_P17_cross_session_data_visualization.md`。

## 2026-09-08：现有数据shape特征优化

- 保持P16＋P17→P00及P00＋P16→P17完整session留出、左右手独立、文件级评价，不增加新采集数据。
- 阶段CNN、周期静息RMS归一化、跨session SupCon均未稳定超过Robust＋GroupNorm稳定段CNN。
- 显式提取起点后1 s的四段相对RMS轨迹、通道占比、早晚变化和通道相关性；Logistic在两个方向均为58.33% Accuracy，方向平均Macro-F1为55.59%。
- 稳定段通道协方差矩阵对数与动态特征组合的RBF-SVM在P00为63.89% Accuracy/64.42% Macro-F1，但P17只有50.00%，暂不作为稳定结论。
- CNN＋动态Logistic固定1:1融合在P17升至61.11% Accuracy/57.73% Macro-F1，在P00仅Macro-F1轻微改善。
- 结论：当前有效信息主要来自显式的抓握建立过程和肌肉协同关系；更长训练、简单静息缩放和当前小样本对比学习不是主要突破口。报告：`docs/reports/phase_34_existing_data_shape_feature_optimization.md`。

## 2026-09-09：DB2 与 shape 的分类难度诊断

完成 DB2 E2 的 40 人×23 动作×6 重复特征提取，统一 1200 Hz / 500 ms；以固定 LDA 与 ExtraTrees 测量动作、身份与本项目 shape/session 的可分性。DB2 完整重复级同人奇偶测试 BA 为 88.66%/85.92%，跨人 29.00%/25.05%；未见动作上的身份识别为 99.46%/97.07%。本项目三 session 的 shape BA 为 40.74%/46.30%，session 识别 99.07%/96.30%。DB2 跨人/动作距离比为 1.427，我们跨 session/shape 为 1.398；DB2 同次采集内前后重复/动作比为 0.502。类别数控制详见 artifacts/analysis/db2_task_difficulty/report.md。DB2 不提供对应的同人多日期 session 标签，身份结果不能当作真实跨 session 结论。

## 2026-09-19：原 85.28% MLP 的随机窗口通道消融与替代模型

- 核对用户提供的 cuboid/cylinder/sphere 三份 TXT：对应 P00/P16/P17 同一人三次采集的 12,528 个窗口，包含左右手及 CYL/SPH 两种抓握，不包含 P01–P15。原代码未写受试者编号，不能据此推断师哥其他环境中的历史数据范围。
- 保持原 seed 42、分层随机 80%/20% 外层划分，实际训练/验证/测试为 8,017/2,005/2,506；MLP 固定 100 epochs，四通道复现 85.28%。
- 完成全部 15 种非空通道组合；删除通道相关成对特征并重算剩余通道 RMS 占比。MLP 最佳减少通道测试值为 EDC＋FCR＋FDS 的 81.13%，下降 4.15 pp。
- 新增 RBF-SVM、Extra Trees、HistGradientBoosting 各 15 组，共计 60 组。四通道测试值为 87.35%/86.47%/87.55%；新增模型按验证集选中四通道 RBF-SVM。
- 所有模型中均没有减少通道后超过同模型四通道的组合。最高减少通道测试值为三通道 EDC＋FCU＋FDS 的梯度提升 83.60%，仅作探索性上限。
- 原 MLP 标准化含验证统计，新增 SVM 仅训练集标准化；单种子随机重叠窗口及重复查看测试集限制了结论，不能等同于跨 session 或全受试者泛化。
- 报告：[Phase 35](reports/phase_35_random_split_channel_ablation_20260919.md)；汇总：[60 组完整指标](../artifacts/channel_ablation_20260919/results_all_60.csv)。逐样本清单、划分、预测、脚本及权重留在本地，不随报告上传。
