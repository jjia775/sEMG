# sEMG 研究任务清单

最后更新：2026-08-29

状态约定：`[ ]` 未开始，`[~]` 进行中，`[x]` 已完成，`[!]` 阻塞或需要人工确认。

## 0. 项目管理与可复现性

- [x] 建立持续更新的任务清单。
- [x] 建立实验方案文档和阶段报告目录。
- [x] 约定原始数据只读，所有修正写入派生清单。
- [x] 约定每完成一个步骤，同时更新本清单、实验日志和阶段报告。
- [x] 固定Python环境并记录首批数据审计依赖。
- [x] 为核心滤波函数建立自动化测试并验证50 Hz抑制与80 Hz保留。
- [x] 固定模型随机种子`20260827`和首批抓握基线运行配置。

## 1. 数据审计与冻结清单

- [x] 定义文件名解析规则和标准标签字段。
- [x] 编写可重复运行的数据审计程序。
- [x] 扫描全部957个HDF5文件并生成`manifest.csv`。
- [x] 检查参与者、左右手、形状、尺寸和抓握条件覆盖。
- [x] 识别重复条件、缺失条件和路径/文件名标签冲突。
- [x] 生成缺失数据专项报告并确认正式数据缺少5个唯一条件。
- [x] 读取HDF5内部结构、样本数、通道数、数据类型和属性。
- [x] 检查NaN、Inf、恒定通道、异常时长和接近设备量程情况。
- [x] 将P04L 54.28秒和P05L 40.68秒的录制异常文件标记为`include_main=false`。
- [x] 已确认`P11/P11R`中误写为`P10_M_R`的30个文件属于P11R。
- [x] P03R重复条件保留较早记录用于主分析，较晚两份标记为`include_main=false`。
- [x] 冻结主分析清单并生成版本哈希。
- [x] 完成第一阶段数据审计报告。

完成标准：每个原始HDF5文件都有唯一清单记录；所有排除、修正和警告均可追溯；主分析清单不包含P00。

## 2. 信号预处理与质量控制

- [x] 实现统一HDF5读取接口和通道顺序验证。
- [x] 核验采样率1200 Hz、单位uV、通道EDC/FCR/FDS/FCU。
- [x] 实现去直流偏置。
- [x] 实现20–450 Hz零相位带通滤波。
- [x] 实现50 Hz及谐波陷波方案。
- [x] 生成全量滤波前后PSD统计、幅值和文件级质量指标。
- [x] 校准`pass/warning/exclude`质量规则；当前883 pass、10 warning、0 exclude。
- [x] 确定派生数据策略：原始HDF5保持只读，预处理按配置即时计算，文件级结果由冻结清单和`file_qc.csv`索引。
- [~] 已保留原始、带通和带通+陷波指标；模型阶段继续比较有无陷波敏感性。

完成标准：所有纳入文件均可使用同一接口读取和预处理，质量判断可复现。

## 3. 分段、窗口与特征

- [x] 实现协议时间初始分段：5秒休息+5秒抓握，共5次。
- [x] 使用100 ms RMS包络校正实际抓握起点和可验证的终点。
- [x] 使用检测稳定区与标称稳定区交集，排除动作转换区。
- [x] 核验正常、终点回退、最短稳定区和最弱活动分离示例，状态判断4/4符合预期。
- [x] 实现500 ms窗口、250 ms步长并生成59,299个主窗口。
- [x] 实现250/500/1000 ms窗口敏感性配置。
- [x] 提取时域特征。
- [x] 提取频域特征。
- [x] 提取通道比例与通道间特征。
- [x] 建立窗口到参与者/手/文件/周期的层级索引并通过完整性验证。

完成标准：特征表不存在跨参与者信息混合，并能追溯到原始文件和时间范围。

## 4. 训练与验证框架

- [x] 建立15折参与者级外层LOSO划分并验证每名参与者仅测试一次。
- [x] 建立训练参与者内部5折GroupKFold调参，选择指标为文件级Balanced Accuracy。
- [x] 将填补、缩放、单变量特征选择放入训练折Pipeline。
- [x] 建立窗口→周期→文件级正类分数汇总。
- [x] 实现参与者级指标和10,000次Bootstrap置信区间。
- [x] 建立多数类、LDA、Logistic Regression和Linear SVM基线。
- [x] 固化模型输出验证：内外层参与者泄漏0，预测覆盖和唯一性检查全部通过。

完成标准：同一参与者的左右手、文件、重复和窗口绝不跨训练/测试折。

## 5. 三个主要预测任务

- [~] 抓握模型：已完成四个线性/多数类基线和三个高级经典模型，稳健性分析待完成。
- [ ] 形状模型：主分析仅SPH，预测cuboid/cylinder/sphere。
- [ ] 尺寸六分类模型。
- [ ] 尺寸有序/回归模型。
- [x] 训练RBF-SVM、Extra Trees和梯度提升模型。
- [x] 生成全部抓握模型的总体置信区间比较图和参与者级模型热力图。
- [ ] 完成30类完整条件次要任务。
- [~] 已输出抓握基线和高级模型的文件级与参与者级混淆矩阵、指标和95%区间；其他任务待完成。

## 6. 稳健性、深度学习与最终报告

- [ ] 通道消融：4/3/2/1通道。
- [ ] 左手、右手、双手与跨手测试。
- [ ] P11R纳入/排除敏感性分析。
- [ ] P03R纳入/排除敏感性分析。
- [ ] 滤波、窗口长度和归一化敏感性分析。
- [ ] 小型1D CNN或TCN基线。
- [ ] 多随机种子重复实验。
- [ ] 汇总参与者级95%置信区间。
- [ ] 完成方法、结果、局限性和可复现性报告。
- [ ] 生成最终论文图表与模型卡。

## 7. Shape CNN下一轮准确率优化（严格按顺序）

- [x] 参与者内文件级5折诊断：共享size embedding CNN完整534文件Accuracy 0.5655、Macro-F1 0.5664、Balanced Accuracy 0.5652；同一文件窗口未跨集合。
- [x] 严格LOSO 1/2/3-shot校准：3-shot原型法在剩余399文件上Accuracy 0.4637，对相同文件零校准提高约5.26个百分点；直接微调不稳定。
- [x] 原始波形+STFT双分支P01–P03为Macro-F1 0.3799、BAcc 0.4221，未超过相同折基线，不扩展。
- [x] 同文件窗口自监督预训练P01–P03为Macro-F1 0.3794、BAcc 0.4099，未提升，不扩展。
- [x] feature-space MixStyle P01–P03为Macro-F1 0.3336、BAcc 0.3843，明显下降，不扩展。
- [x] 3-shot原型校准完成3个随机种子：同一399文件Accuracy均值0.4687、种子标准差0.0082。
- [x] 最终比较完成：零校准集成+三个3-shot原型模型等权融合，在399份非校准文件Accuracy 0.5013、Macro-F1 0.4981、BAcc 0.5008。
- [ ] 每项完成后同步更新`docs/CNN_DEVELOPMENT_LOG.md`、优化清单和对应阶段报告，记录准确率、Macro-F1、Balanced Accuracy、停止依据和结果分析。

执行约束：主结论继续使用参与者级严格LOSO；参与者内80/20仅用于判断可分性上限；few-shot和使用无标签测试统计的实验必须与零校准inductive结果分开报告。

## 8. Shape任务12人训练/3人测试统一重评

- [x] 冻结5个参与者级外层折，每折12人训练、3人测试，15名参与者各测试一次。
- [x] 在完全相同的五折和534份SPH shape文件上重跑LDA、Logistic Regression、Linear SVM、Extra Trees和Hist Gradient Boosting。
- [x] 在相同五折上重跑普通CNN、size-specific CNN和同尺寸MixUp CNN；内部验证选择epoch后用全部12人重训。
- [x] 在相同文件和折上重算经典/CNN概率集成。
- [x] 统一输出Accuracy、Macro-F1、Balanced Accuracy、类别召回、混淆矩阵和参与者差异。
- [x] 验证每名参与者恰好测试一次、训练/测试参与者零重叠、每个模型预测同一534文件。
- [x] 更新CNN开发日志、实验日志和独立阶段报告；保留原15折LOSO结果，不覆盖。

结果：最佳单模型为size-specific MixUp CNN（Accuracy 43.07%，Macro-F1 42.18%）；最佳总体方案为size-specific CNN + MixUp CNN + Extra Trees等权概率集成（Accuracy 43.82%，Macro-F1 42.82%，Balanced Accuracy 43.74%）。

## 9. Shape替代模型顺序优化（统一12人训练/3人测试）

- [x] Multivariate MiniROCKET共享分类器与size-specific分类器：两者Accuracy均为44.19%；size-specific Macro-F1 43.99%，成为新最佳单模型。
- [x] MiniROCKET与当前最佳CNN/经典模型概率集成：MiniROCKET-size + MixUp CNN + Extra Trees为Accuracy 44.38%、Macro-F1 44.02%、BAcc 44.33%，成为新最佳总体方案。
- [-] 轻量TCN＋size-specific MixUp：Accuracy 41.76%、Macro-F1 40.24%、BAcc 41.70%，低于基准，不保留。
- [x] sEMG版EEGNet＋size-specific MixUp：Accuracy 43.07%、Macro-F1 42.40%、BAcc 42.99%；未达到单模型保留门槛，保留概率供最终集成检查。
- [-] 共享shape主头＋尺寸低秩残差CNN：Accuracy 42.13%、Macro-F1 40.34%、BAcc 42.00%，cylinder recall仅18.75%，不保留。
- [x] 最佳新候选size-specific MiniROCKET完成3个训练随机种子：Accuracy为44.19%/46.25%/44.38%，均值44.94%±0.93%；Macro-F1均值44.81%±0.96%。最高单次种子不单独作为最终主结论。
- [x] 使用相同534文件重算最终概率集成：三个MiniROCKET种子 + MixUp CNN + Extra Trees五成员等权融合达到Accuracy 44.57%、Macro-F1 44.40%、BAcc 44.53%，成为新的稳健零校准主结果。
- [x] 每项已记录Accuracy、Macro-F1、Balanced Accuracy、类别召回、停止依据和分析；统一比较程序验证28个结果均覆盖同一534文件、15名参与者和5个固定fold。

执行约束：固定`configs/shape_grouped_12_train_3_test.json`中的5个外层fold；测试参与者不参与归一化、选参、epoch选择或集成权重选择；所有结果与当前43.82%零校准集成和43.07%最佳单模型比较。

## 10. Shape单CNN优化（统一12人训练/3人测试）

- [-] 五成员Teacher→单CNN知识蒸馏：温度2/3/4仅在训练参与者内部选择；Accuracy 41.39%、Macro-F1 39.79%、BAcc 41.27%，低于原MixUp CNN，不保留。
- [-] InceptionTime多尺度CNN：15/31/63/127并行卷积＋残差＋通道注意力；Accuracy 40.82%、Macro-F1 40.63%、BAcc 40.77%，提升未跨fold复现，不保留。
- [x] 蒸馏CNN＋SWA单权重：Accuracy 43.07%、Macro-F1 42.46%、BAcc 43.03%；为当前Macro-F1最高的单CNN，但相对原CNN仅+0.28个百分点，未达到1个百分点保留门槛。
- [x] 数据一致性验证：新增3个结果均覆盖相同534文件、15名参与者和5个固定fold；统一比较现共验证31个候选结果。
- [x] 完整方案、结果、停止依据和分析已记录至`docs/reports/phase_17_shape_single_cnn_optimization.md`。

执行约束：知识蒸馏Teacher按外层fold重新拟合，外层测试参与者不参与Teacher训练或软标签生成；SWA推理只使用单套CNN权重。

## 11. Shape CNN训练充分性与SWA稳定性

- [x] 固定Size-specific MixUp CNN，完成120-epoch Cosine训练；逐epoch记录训练Loss、训练Accuracy和文件级验证指标。
- [x] 完成不带蒸馏的SWA：第80–120 epoch权重平均，最终重新估计BatchNorm统计，推理只使用单套CNN权重。
- [x] 首种子SWA达到Accuracy 43.82%、Macro-F1 43.22%、BAcc 43.85%，超过0.5个百分点扩展门槛。
- [x] 完成三个随机种子稳定性验证：Cosine均值Accuracy 42.95%±0.71%、Macro-F1 42.27%±0.77%；SWA均值Accuracy 42.57%±1.07%、Macro-F1 42.04%±1.13%。
- [-] 长训练/SWA稳定提升未确认：首种子提升未在另外两个种子复现，不保留为新的稳定单CNN方案。
- [x] 过拟合诊断：第120 epoch时13/15个训练组合文件Macro-F1为1.000，另外两个为0.991和0.997，但验证Macro-F1仅约0.37–0.47。
- [x] 新增6个结果均通过相同534文件、15名参与者和5个固定fold校验；统一比较现共验证37个候选结果。
- [x] 完整记录已写入`docs/reports/phase_18_shape_cnn_training_sufficiency.md`。

结论：部分fold的原早停确实偏早，但额外epochs主要增加训练参与者记忆，不能稳定改善新参与者泛化；不再继续无约束增加训练次数。

## 12. Shape CNN参与者稳健训练（统一12人训练/3人测试）

- [-] 仅多组内部验证：12名外层训练参与者分3个内部fold，以`mean Macro-F1 - 0.25×std`选择epoch；首种子Accuracy 39.51%、Macro-F1 37.44%、BAcc 39.41%，明显下降，不扩展种子。
- [x] Participant GroupDRO：在同尺寸MixUp基础上动态上调困难训练参与者损失权重；首种子Accuracy 45.51%、Macro-F1 45.39%，触发稳定性复跑。
- [x] GroupDRO完成3个随机种子：Accuracy均值44.38%±1.00%、Macro-F1 44.10%±0.97%、BAcc 44.35%±1.00%。
- [x] 相对原MixUp CNN三种子均值提高Accuracy 1.31 pp、Macro-F1 1.92 pp；cylinder recall均值由26.70%提高至38.26%，通过保留门槛。
- [x] 三种子均验证相同534文件、15名参与者、5个固定fold；统一比较现共验证41个候选结果。
- [x] 完整记录已写入`docs/reports/phase_19_shape_cnn_multigroup_groupdro.md`。
- [ ] 下一项：仅用外层训练参与者进行`CYL+SPH`双抓握预训练，再微调`SPH` shape；禁止使用测试参与者的任何抓握文件。
- [ ] 后续：测试窗口＋周期＋文件联合损失，并组合已经通过门槛的训练方法。

结论：Participant GroupDRO是当前已确认能够稳定提升的单CNN训练方式；最高单种子45.51%仅作为观测值，主结论使用三种子均值44.38%。

## 13. Shape GroupDRO预测分布诊断

- [x] 输出固定种子单CNN与三种子概率平均的raw/normalized confusion matrix。
- [x] 输出predict-vs-true spread和各真实shape正确类别概率的violin/散点分布。
- [x] 输出原始概率直方图、logit Q–Q图、Shapiro和D’Agostino正态性检验。
- [x] 输出Mann–Whitney one-vs-rest分离检验和ROC-AUC；cuboid/cylinder/sphere为0.604/0.588/0.672。
- [x] 明确shape为无序类别，0/1/2显示编码不支持线性回归解释。
- [x] 生成推荐正式四面板图：归一化混淆矩阵＋概率分布＋ROC＋参与者×类别Recall热力图。
- [x] 完整记录已写入`docs/reports/phase_20_shape_groupdro_confusion_distribution.md`。

结论：三类原始正确类别概率均非正态；logit后只有sphere近似正态。准确率受限的主要证据是类别输出分布重叠，尤其cylinder分离度较弱。
