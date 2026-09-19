# sEMG 研究任务清单

最后更新：2026-09-19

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

## 14. Size连续回归（统一12人训练/3人测试）

- [x] 冻结与shape任务相同的534个`SPH`文件和5个参与者级12/3 folds。
- [x] 完成Ridge、ElasticNet、Linear SVR、Extra Trees和Hist Gradient Boosting经典回归基线；最佳MAE为ElasticNet 12.72 mm。
- [x] 完成5,000核MiniROCKET+Ridge；MAE 13.11 mm，±10 mm命中率45.88%。
- [x] 完成Huber CNN；MAE 13.54 mm，六档Accuracy 21.35%。
- [x] 完成Huber+CORAL CNN；MAE 13.10 mm，六档Accuracy 23.78%。
- [x] 审计所有候选覆盖相同534文件和fold 1–5；测试参与者不参与归一化、选参或epoch选择。
- [x] 记录方案、结果与分析至`docs/SIZE_CNN_DEVELOPMENT_LOG.md`和Phase 21报告。
- [ ] 下一项：Huber+CORAL + Participant GroupDRO。
- [ ] 后续：shape辅助头、周期/文件级MIL回归、幅值归一化敏感性、已知shape上限、leave-one-size-out插值测试。

结论：连续毫米误差当前首选ElasticNet；单CNN首选Huber+CORAL。CORAL有效但CNN未超过经典模型，下一轮优先处理跨参与者稳健性。

## 15. Size六档直接分类（统一12人训练/3人测试）

- [x] Softmax六分类CNN：Accuracy 23.22%，Macro-F1 19.21%。
- [x] 严格单调CORAL档位CNN：Accuracy 21.54%，Macro-F1 21.33%，平均档位误差1.599。
- [x] CE+CORAL+Huber联合CNN：Accuracy 24.16%，Macro-F1 22.04%，成为当前最佳档位CNN。
- [-] 联合CNN+Participant GroupDRO：Accuracy 23.60%，Macro-F1 19.97%，未提升。
- [x] 标准CORAL阈值计数解码复核并重跑完整五折；初次错误argmax解码结果作废。
- [x] 审计四个候选均覆盖同一534文件、15名参与者和fold 1–5。
- [x] 与既有Linear SVR映射比较：Accuracy同为24.16%，但Linear SVR Macro-F1 22.72%、平均档位误差1.272，仍为总体最佳档位方案。
- [ ] 下一项：距离敏感Softmax损失或Linear SVR→联合CNN知识蒸馏。

结论：直接分类可以改善CNN的完全命中率，但没有超过经典回归映射；有序监督适合作为辅助损失，不宜单独作为输出头。

## 16. Size小/中/大三档重新训练

- [x] 冻结标签映射：30/40=小，50/60=中，70/80=大。
- [x] 三档Softmax CNN：Accuracy 43.82%，Macro-F1 42.04%。
- [x] 两阈值Ordinal CNN：Accuracy 44.38%，Macro-F1 42.60%。
- [x] CE+Ordinal+Huber联合CNN：Accuracy 46.25%，Macro-F1 44.92%，当前最佳三档CNN。
- [-] 联合CNN+GroupDRO：Accuracy 44.38%，Macro-F1 41.92%，不保留。
- [x] 五个经典模型三档重训；Logistic Regression为最佳单模型，Accuracy 47.19%、Macro-F1 46.15%。
- [x] Logistic+联合CNN等权融合：Accuracy 47.38%、Macro-F1 45.92%，作为最高Accuracy方案记录。
- [x] 审计九个单模型和融合均覆盖相同534文件和fold 1–5；28项测试通过。
- [ ] 下一项：针对medium类进行边界增强、距离敏感损失和参与者幅值校准。

结论：三档任务明显比六档可行，但medium Recall仍只有约24%–28%；后续优化应围绕中类分离，而不是单纯增加网络容量。

## 17. Shape Participant GroupDRO超参数调优

- [x] 将MixUp alpha、GroupDRO rate、学习率、weight decay和dropout改为可配置参数。
- [x] 第一轮在每个外层12名训练参与者内执行3折嵌套搜索：GroupDRO rate `{0.003,0.01,0.03}` × MixUp alpha `{0.1,0.2,0.4}`。
- [x] 完成固定5个12人训练/3人测试外层fold；外部测试参与者只在选参结束后评估一次。
- [-] 第一轮未通过继续门槛：Accuracy 44.01%、Macro-F1 43.20%，相对固定参数基线下降1.50/2.19 pp。
- [-] 第二轮学习率、weight decay和dropout搜索按预设停止规则取消。
- [-] 多随机种子扩展因第一轮未通过门槛而取消。
- [x] 诊断主要退化为cylinder Recall从42.61%降至27.84%；五折超参数选择不稳定。
- [x] 28项单元测试全部通过，完整结果和分析写入`docs/reports/phase_24_shape_groupdro_hyperparameter_tuning.md`。

结论：逐fold嵌套超参数选择没有超过固定参数GroupDRO；当前数据规模下，扩大普通网格搜索不值得继续。固定参数GroupDRO仍是首选单CNN训练方法。

## 18. Shape参与者×左右手独立CNN

- [x] 将15名参与者左右手拆分为30个独立建模任务。
- [x] 每组执行文件级5折80%/20%；同一文件窗口不跨训练和测试，每个文件恰好测试一次。
- [x] 使用共享size-embedding CNN固定20 epochs，共完成150次训练。
- [x] 总体Accuracy 65.73%、Macro-F1 65.76%、BAcc 65.76%。
- [x] 相对参与者独立、双手合并模型提高9.18/9.12/9.23 pp。
- [x] 左手Accuracy 69.14%，右手62.26%；15名参与者中11名提高、4名下降。
- [x] 新增划分单元测试，项目29项测试全部通过。
- [x] 完整记录写入`docs/reports/phase_25_shape_participant_hand_specific_cnn.md`。
- [ ] 后续候选：其他参与者预训练CNN＋目标参与者/手Adapter或分类头微调。

结论：左右手域差异是个人shape模型的重要误差来源；拆手独立建模显著提高准确率，但需要目标参与者每只手约80%的标注数据，不属于零校准方案。

## 19. Shape参与者×手CNN过拟合审计

- [x] 审计534个文件级预测：534个唯一文件、0重复，同文件窗口不跨训练测试。
- [x] 为全部150个fold模型补充训练文件Accuracy、Macro-F1和泛化差距。
- [x] 完成5/20/40/80 epochs全量对照：测试Accuracy 56.37%/65.73%/68.91%/71.16%。
- [x] 完成20 epochs三个随机种子：Accuracy 66.29%±0.68%，训练—测试差距26.94%±0.61%。
- [x] 冻结80 epochs并完成三个随机种子：Accuracy 71.54%±0.37%，Macro-F1 71.50%±0.37%。
- [x] 完成20→80 epochs同种子配对：Accuracy平均提高5.24±0.68 pp，三个种子均提高。
- [x] 检查全部30个参与者×手组合：22组差距超过20 pp，12组超过30 pp。
- [x] 审计采集时间：29/30组为同日采集，缺少真正跨session数据。
- [x] 完整记录写入`docs/reports/phase_26_shape_participant_hand_overfitting_audit.md`。
- [ ] 下一项：群体预训练共享编码器＋个人手分类头/Adapter，在相同折上与从头训练比较。
- [ ] 数据采集优先项：不同日期重新佩戴电极的第二session，用于session整体留出评估。

结论：存在明确的小样本容量过拟合，但未发现文件泄漏；80 epochs三种子稳定提高到71.54%±0.37%，且训练—测试差距没有扩大。该结果只代表同session强个性化泛化，跨session能力仍未验证。

## 20. P00原始数据处理与左右手单次训练

- [x] 从原始目录识别P00的60个HDF5，建立独立实验manifest，不修改正式15人数据集。
- [x] 完成信号QC；确认warning只来自通道名缺失，并用逻辑通道5/7/13/15验证EDC/FCR/FDS/FCU顺序。
- [x] 完成滤波与分段；shape所用36个SPH文件和180个周期全部pass。
- [x] 生成2,501个500 ms窗口，左右手分别执行一次文件级80%/20%训练测试。
- [x] P00-L Accuracy 33.33%，P00-R 75.00%，合并57.14%；保存两套模型权重。
- [x] 记录训练100%与测试差距，并注明单折小测试集的高方差限制。

结论：P00原始数据能够正常进入现有CNN流程，但左手单次划分明显过拟合；要稳定评估P00，应继续完成全五折而不是依赖本次7个测试文件。

## 21. P16＋P17训练、P00测试的跨session实验

- [x] 检查P16/P17目录结构、文件数、标签覆盖、哈希重复和采集日期。
- [x] 识别并排除P16目录下嵌套的P16/P17副本，共120个多余文件路径；未删除原始数据。
- [x] 为P00/P16/P17生成180文件独立manifest并重新执行QC、滤波和分段。
- [x] 确认P16/P17规范120文件全部通过QC，本次108个SPH shape文件全部通过分段。
- [x] 左右手分别使用P16＋P17训练、P00完整测试，size-embedding CNN固定80 epochs。
- [x] 完成三个随机种子；Accuracy 36.11%±4.81%，Macro-F1 31.50%±2.52%。
- [x] 保存每个种子的左右手权重、逐文件概率、混淆矩阵数据和汇总指标。
- [x] 分析类别失败与session幅值漂移，完整记录至`docs/reports/phase_29_P16_P17_train_P00_cross_session_shape.md`。
- [ ] 下一项：P16训练/P17验证选择epoch与增强参数，P00保持一次性最终测试。
- [ ] 下一项：session-balanced采样＋逐周期robust/RMS归一化＋幅值增强。

结论：同一人的跨日期重新采集仍产生明显domain shift；当前CNN三种子均值只略高于三分类随机水平，cylinder是最主要失败类别。继续增加epochs不是优先方向。

## 22. P16＋P17跨session early stopping

- [x] 添加不使用P00的双向跨session验证：P16→P17与P17→P16。
- [x] 按两方向文件级Macro-F1均值实施early stopping，最少5 epochs、patience 10、最大80 epochs。
- [x] 选出最佳epoch后用完整P16＋P17重新训练，再对P00进行一次最终测试。
- [x] 保存每轮验证历史、所选epoch、停止epoch、权重和逐文件预测。
- [x] 完成三个随机种子：Accuracy 35.19%±1.60%，Macro-F1 30.02%±1.94%。
- [-] 未超过固定80 epochs：Accuracy -0.93 pp、Macro-F1 -1.48 pp，因此不升级为性能默认值。
- [x] 新增早停逻辑单元测试并记录到`docs/reports/phase_30_P16_P17_cross_session_early_stopping.md`。
- [ ] 后续：在早停框架内加入session-balanced sampling和幅值归一化/增强后重新评估。

结论：早停将训练—测试差距减少20.83 pp，但主要通过降低训练拟合实现，P00性能没有提高；当前只有两个训练session，验证信号不足以稳定选择跨session最佳epoch。

## 23. 跨session准确率顺序优化

- [x] 比较训练集Z-score、联合RMS、逐通道RMS和逐通道Robust归一化。
- [x] 保留逐通道Robust：Accuracy 49.07%±1.60%，相对原CNN提高12.96 pp。
- [-] Session增益/噪声/时间平移/Channel Dropout：40.74%±5.78%，停止。
- [-] Session＋shape＋size平衡采样：38.89%±7.35%，停止。
- [x] Robust＋GroupNorm：50.00%±2.78%，当前Accuracy最佳。
- [-] 半宽GroupNorm＋Dropout＋Label Smoothing：43.52%±6.42%，停止。
- [x] 五种经典模型同协议基线：最佳38.89%，未超过CNN。
- [x] MiniROCKET：shared 47.22%±0.00%；size-specific 45.37%±5.78%、Macro-F1 43.13%±7.06%。
- [-] P16/P17 CORAL隐藏特征对齐：43.52%±1.60%，cylinder Recall为0，停止。
- [-] P01–P15预训练＋P16/P17微调：46.30%±1.60%，停止。
- [-] Robust＋GroupNorm early stopping：47.22%±10.02%，单次55.56%不稳定，不保留。
- [x] 固定1:1 CNN＋MiniROCKET融合：Accuracy 50.00%，Macro-F1 42.15%，仅轻微改善。
- [x] 方案、结果和分析写入`docs/reports/phase_31_cross_session_sequential_optimization.md`。
- [ ] 冻结Robust＋GroupNorm后，使用新采集P18进行一次性最终验证。
- [ ] 如允许使用P00无标签数据：单独建立无监督测试域适配实验。
- [ ] 如允许少量P00标签：单独建立1-shot/3-shot校准实验。

结论：Robust＋GroupNorm将平均Accuracy提升至50.00%，但模型仍主要依赖sphere；继续在相同P00上调参会放大选择偏差，下一步应使用新session验证或明确切换到校准协议。

## 24. P00＋P16训练、P17测试

- [x] 冻结当前最佳Robust＋GroupNorm size-embedding CNN配置。
- [x] P00＋P16训练，P17完整测试；归一化、梯度和选模均不使用P17。
- [x] 左右手分别训练80 epochs，完成种子20260907/08/09。
- [x] 三种子Accuracy 58.33%±4.81%，Macro-F1 47.89%±3.49%。
- [x] 确认36个P17测试文件均唯一、没有训练测试文件交叉。
- [x] 诊断三种子cuboid Recall均为0；总体分数主要由cylinder和sphere贡献。
- [x] 结果写入`docs/reports/phase_32_P00_P16_train_P17_cross_session_shape.md`。
- [ ] 下一项：针对P00/P16/P17的cuboid做波形、频谱、通道统计和标签/动作一致性专项对比。

结论：交换session方向后总体Accuracy提高到58.33%，但cuboid完全失败，不能把总体提升理解为稳定三分类能力。

## 25. P00 / P16 / P17跨session数据可视化诊断

- [x] 仅选择108个SPH文件，并核对3 session × 2 hand × 3 shape × 6 size条件完整配对。
- [x] 将12,528个重叠窗口按文件聚合为108个独立文件级样本。
- [x] 输出幅值/频率/通道占比总览、PCA/质心距离及条件匹配RMS曲线三张主图。
- [x] 完成相同条件留一的session分类诊断：Accuracy 97.22%。
- [x] 完成留一session的shape线性诊断：Accuracy 46.30%。
- [x] 完成配对距离比较：同shape跨session距离为同session跨shape距离的1.40倍。
- [x] 完成幅值、通道比例、频谱、时间事件特征消融，确认多种特征均包含强session指纹。
- [x] 检查P17-cuboid质心；最近历史质心为P16-cylinder，但不据此判定标签错误。
- [x] 结果写入`docs/reports/phase_33_P00_P16_P17_cross_session_data_visualization.md`。
- [ ] 人工核对P17 cuboid的实验记录/视频、物体和动作执行。
- [ ] 冻结方法并采集P18，作为新的未见session一次性验证集。

结论：已定量确认session domain shift大于shape差异，是当前跨session准确率难以提升的主要原因；后续应优先改善采集一致性并增加独立session，而不是继续盲目加深网络。

## 26. 不增加数据的shape特征优化

- [x] 比较onset、transition、early-hold、late-hold阶段CNN。
- [-] transition CNN：两个跨session方向均约50.93%，未稳定超过稳定段CNN。
- [-] 周期静息RMS参考归一化：两个方向均下降，不保留。
- [-] 跨session shape＋size SupCon：均值未提升且随机种子波动增大，不保留。
- [x] 新增稳定段Riemannian通道协方差特征。
- [x] 新增抓握起点后1 s的transition dynamics特征。
- [x] Transition dynamics＋Logistic在两个方向均为58.33% Accuracy，方向平均Macro-F1 55.59%，保留为最稳候选。
- [~] 协方差＋transition RBF-SVM在P00达到63.89%/64.42%，但P17为50.00%，只作探索性上限。
- [~] CNN＋transition Logistic固定1:1融合：P17提高到61.11%/57.73%，P00 Accuracy不变，不作为统一默认方案。
- [x] 输出完整表、融合预测、方法比较图和Phase 34报告。
- [ ] 冻结Transition dynamics＋Logistic；若未来允许新session，仅做一次性最终验证，不再基于P00/P17挑参数。

结论：在不重新采集的限制下，显式动态与肌肉协同特征比继续增加CNN训练复杂度更有效；当前跨方向最稳结果是58.33% Accuracy，不能把单方向63.89%解释为已验证的稳定准确率。

## 27. 原 85.28% 方案的随机窗口通道消融（2026-09-19）

- [x] 确认当前三份 TXT 对应 P00/P16/P17、左右手、CYL/SPH 共 12,528 个窗口；区分当前数据与师哥未知历史数据范围。
- [x] 复现 seed 42 的 8:2 外层划分及四通道 MLP 85.28% 测试准确率。
- [x] 完成 MLP 全部 15 种通道组合，删除相关成对特征并重算 RMS 占比。
- [x] 完成 RBF-SVM、Extra Trees、梯度提升各 15 组，共 60 组固定划分实验。
- [x] 核对全部预测、划分、准确率和汇总表；记录验证选择与测试最高分的区别。
- [x] 整理 Phase 35 报告、60 组完整指标、图表、来源哈希、划分与预测证据和执行脚本。
- [ ] 后续独立任务：训练集内调参、多种子重复和文件/采集级留出验证。

结论：本轮任何减少通道的组合都未超过同模型四通道。替代模型最高测试准确率为四通道梯度提升 87.55%；按验证选择为四通道 RBF-SVM（测试 87.35%）。结果只适用于当前随机窗口划分，不替代前述严格跨 session 或受试者级实验。
