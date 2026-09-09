# CNN 开发记录：sEMG Shape 分类

状态：规划中  
创建日期：2026-08-29  
当前目标：评估小型 1D CNN 在参与者独立的 shape 三分类任务上的表现。

## 1. 任务定义

- 输入：经过当前统一预处理和稳定区分段后的四通道 sEMG 原始时序窗口。
- 主窗口：500 ms，采样率 1200 Hz，因此单个样本形状为 `4 × 600`（模型实现可使用 `batch × channel × time`）。
- 标签：`cuboid`、`cylinder`、`sphere`。
- 主分析范围：仅使用 `grip=SPH` 的主分析文件，避免抓握方式成为 shape 标签的捷径。
- 当前文件覆盖：534 份文件，其中 cuboid 179、cylinder 176、sphere 179，覆盖 P01–P15。
- 主验证问题：模型能否泛化到训练期间从未出现的新参与者。

## 2. 核心实验原则

1. 原始 HDF5 保持只读，CNN 输入按现有配置即时预处理并通过窗口索引读取。
2. 沿用 15 折参与者级 LOSO；同一参与者的双手、文件、周期和窗口不能跨训练集与测试集。
3. 外层测试参与者只用于最终评估，不用于早停、归一化或超参数选择。
4. 归一化统计量只在每个外层折的训练参与者上估计，并按通道应用。
5. 数据增强仅作用于训练集，验证集和测试集保持确定性。
6. 已确认模型选择以文件级 Macro-F1 为第一主指标，Balanced Accuracy 为并列重要指标；同时报告混淆矩阵、各类别召回率，并保留窗口级和周期级结果。
7. 固定数据清单、配置、随机种子、代码版本和输出哈希，确保结果可复现。

## 3. 开发计划

### 阶段 A：CNN 数据接口与完整性验证

- 新增 CNN 专用配置，明确任务过滤、窗口长度、预处理、归一化、随机种子和输出目录。
- 根据现有 `segments.csv` / 窗口索引，从 HDF5 读取对应的四通道原始片段；不从 80 维手工特征表构造 CNN 输入。
- 校验每个窗口均为 600 个采样点、4 个通道、有限数值，标签与文件清单一致。
- 输出 shape 数据摘要：参与者、手侧、尺寸、类别、文件、周期和窗口数量。
- 建立自动化测试，覆盖标签过滤、窗口边界、通道顺序、训练折归一化和参与者泄漏检查。

验收标准：所有纳入窗口可追溯到唯一文件和周期；不存在越界、标签冲突、非有限值或参与者泄漏。

### 阶段 B：先建立 shape 经典模型对照

- 在相同 shape 数据和相同 LOSO 外层折上，使用现有 80 维特征训练至少一个线性基线和当前表现较好的 Extra Trees。
- 所有模型使用相同的文件级汇总与评价口径。
- 保存外层折、预测、参与者指标和总体置信区间，作为 CNN 的公平参照。

验收标准：CNN 与经典模型的差异来自模型/输入表示，而不是任务过滤、数据划分或评价方式不同。

### 阶段 C：实现小型 1D CNN 基线

- 初始网络采用 3 个时序卷积块：`Conv1d → BatchNorm → ReLU → Pooling`，随后全局平均池化和三分类线性层。
- 初始通道宽度建议为 32/64/128，卷积核覆盖短、中等时间尺度；模型规模保持较小以降低当前样本量下的过拟合风险。
- 损失函数使用三分类交叉熵；若窗口类别实测失衡明显，再启用训练折类别权重。
- 优化器建议 AdamW，并使用学习率调度、早停、权重衰减和梯度裁剪。
- 每个外层折从训练参与者中再划分参与者级验证集用于早停；测试参与者全程隔离。
- 保存最佳权重、训练曲线、运行时间、参数量和峰值显存/内存信息。

验收标准：单折烟雾测试可完整训练、保存和复现；全 LOSO 运行无数据泄漏，且预测覆盖全部测试文件。

### 阶段 D：有限且预先约束的调参

- 仅比较少量关键因素：网络宽度、卷积核组合、dropout、学习率和权重衰减。
- 先在固定开发折或训练参与者内部验证上缩小候选范围，再运行完整 LOSO，避免计算量失控。
- 不根据外层测试参与者结果反复修改超参数。
- 至少使用 3 个随机种子复跑最终配置，报告均值和波动；若资源允许再扩展到 5 个种子。

验收标准：最终配置有明确选择依据，且不是针对某个测试参与者调优。

### 阶段 E：聚合评价与误差分析

- 窗口概率先按周期平均，再按文件平均，最终以最大平均概率给出类别预测。
- 报告窗口级、周期级和文件级 Accuracy、Balanced Accuracy、Macro-F1及三分类混淆矩阵。
- 以参与者为重采样单位计算 95% Bootstrap 置信区间。
- 输出 15 名参与者的文件级指标、类别召回率、左右手/尺寸分层结果和置信度分布。
- 将 CNN 与 shape 经典基线进行配对的参与者级比较，避免只比较总体池化准确率。
- 重点检查模型是否依赖幅值/尺寸线索，以及 cylinder 与其他形状之间的混淆模式。

验收标准：结论同时反映总体表现、参与者差异和类别错误，不以单一准确率下结论。

### 阶段 F：稳健性与消融（主结果完成后）

- 窗口长度：250/500/1000 ms。
- 输入归一化：训练折通道 z-score、窗口内通道标准化、幅值保留方案。
- 信号处理：带通+陷波与仅带通。
- 通道消融：4/3/2/1 通道。
- 手侧：左手、右手、双手训练，以及跨手泛化。
- 可选增强：小幅高斯噪声、时间平移、幅值缩放和通道 dropout；逐项启用并做消融。

验收标准：主结论不依赖单一窗口、预处理或随机种子；增强仅在参与者独立验证中证明确有收益时保留。

## 4. 建议代码与产物结构

- `configs/modeling_shape_cnn.json`：任务、模型和训练参数。
- `src/semg_pipeline/cnn_data.py`：原始窗口数据集、折内归一化和训练增强。
- `src/semg_pipeline/cnn_models.py`：小型 1D CNN 定义。
- `src/semg_pipeline/run_shape_cnn.py`：LOSO 训练、早停、预测和聚合。
- `src/semg_pipeline/validate_shape_cnn_outputs.py`：泄漏、覆盖、唯一性和指标复算。
- `tests/test_cnn_data.py`、`tests/test_cnn_models.py`：数据与模型测试。
- `artifacts/modeling/shape_cnn/`：配置快照、权重、训练历史、预测、指标和图表。
- `docs/reports/phase_06_shape_cnn.md`：完成后的正式阶段报告。

## 5. 首轮最小可行实验（MVP）

1. 冻结 `SPH → shape 三分类` 数据清单并生成数量审计。
2. 完成 shape 经典基线，固定对照结果。
3. 用一个外层折完成 1D CNN 数据读取和训练烟雾测试。
4. 使用单一预先定义配置运行 15 折 LOSO。
5. 汇总文件级 Macro-F1、Balanced Accuracy、混淆矩阵和参与者差异。
6. 若 CNN 有稳定信号，再进行 3 随机种子和有限调参；若没有，先诊断归一化、过拟合和跨参与者域偏移。

## 6. 暂定成功标准

- 工程成功：完整 LOSO 可复现运行，验证程序确认零泄漏、零缺失预测和输出哈希完整。
- 基线价值：CNN 的文件级 Macro-F1 与最佳经典 shape 基线至少相当，且没有明显牺牲少数类别召回率。
- 明确改进：参与者级配对结果和 95% 区间支持 CNN 的提升，而不是仅有池化指标的小幅变化。
- 即使未超过经典模型，只要能明确定位过拟合、个体差异或输入表示限制，也视为有效实验结论。

## 7. 已确认的实施决策

1. 已确认使用 PyTorch；实现阶段需要检测并记录 PyTorch、CUDA、cuDNN 和显卡版本。
2. 已确认当前环境有 NVIDIA GPU，完整实验运行时间可根据需要决定；首轮仍采用小型模型和有限候选，待单折基准后估算完整 LOSO 时间。
3. 已确认 shape 主任务严格使用 `grip=SPH`，在相同抓握方式下预测 cuboid/cylinder/sphere，降低模型利用抓握方式与形状关联作为捷径的风险。
4. 已确认文件级 Macro-F1 为第一主指标；同时报告文件级 Balanced Accuracy、三分类混淆矩阵和各类别召回率。

## 8. 开发日志

### 2026-08-29：规划建立

- 核对现有研究方案、任务清单、预处理、分段、窗口和 LOSO 建模框架。
- 确认主 shape 定义为仅 SPH 抓握下的 cuboid/cylinder/sphere 三分类。
- 冻结首选输入方向为四通道预处理原始时序窗口，而非手工特征向量。
- 统计主分析候选文件共 534 份：cuboid 179、cylinder 176、sphere 179，覆盖 15 名正式参与者。
- 用户确认使用 PyTorch，运行环境具有 NVIDIA GPU，完整实验时长可按实验需要确定。
- 用户确认 shape 主任务仅使用 SPH 抓握，第一主指标采用文件级 Macro-F1，并同步报告 Balanced Accuracy、混淆矩阵和各类别召回率。
- 当前尚未实现 CNN 或运行训练；下一条日志应记录 CUDA 环境检测和单折训练耗时。

### 2026-08-29：CNN 原型与单折烟雾测试

- 新增 `configs/modeling_shape_cnn.json`，冻结 SPH 抓握下的三分类任务、500 ms窗口、小型三卷积块网络和首轮训练参数。
- 新增原始时序窗口索引、HDF5即时预处理、训练折逐通道归一化、参与者级 LOSO 和参与者级验证集划分。
- 新增 PyTorch 1D CNN、GPU混合精度训练、早停、文件级概率聚合、Macro-F1/Balanced Accuracy/混淆矩阵输出和折级权重保存。
- 新增 CNN 数据与模型测试；项目测试共14项，全部通过。
- 环境确认：NVIDIA GeForce RTX 5080（16 GB），PyTorch 2.11.0+cu128，CUDA 12.8 可用。
- 真实数据索引包含35,376个窗口、534份文件和15名参与者。
- 完成 P01 单外层折、2 epoch端到端烟雾测试；文件级 Macro-F1为0.145、Balanced Accuracy为0.278。该运行只验证管线，不作为模型效果结论。
- 烟雾测试从数据物化到输出完成约20秒；完整训练时间需根据早停轮数重新估算。
- 下一步：增加输出验证程序，运行充分 epoch 的单折开发实验，检查训练曲线、过拟合和类别预测分布后再决定是否启动15折。

### 2026-08-29：P01 充分训练开发折

- 使用 P01 作为外层测试参与者，P04/P15作为训练集内部验证参与者，其余12名参与者用于拟合。
- 训练窗口28,229个、验证窗口4,760个、测试窗口2,387个；早停在第11个epoch结束，纯训练阶段约6.35秒。
- 训练损失从1.014下降到0.733，说明优化过程正常；最佳验证文件级 Macro-F1为0.457。
- P01测试文件级 Macro-F1为0.145、Balanced Accuracy为0.278；36份测试文件中34份被预测为cylinder，cuboid和sphere召回率均为0。
- 该结果显示当前配置存在明显的跨参与者泛化/类别塌缩问题，不能直接据此否定 CNN，但不建议立刻运行完整15折。
- 下一步优先检查：训练折/验证折类别分布、归一化策略、窗口与文件级预测分布、类别权重、学习率调度，以及P01是否同样是经典shape基线的困难参与者。

### 2026-08-29：P01 类别塌缩诊断

- 排除类别不平衡：训练窗口为11,102/10,867/11,020，P01测试窗口为810/783/794；P01三类文件均为12份。
- CNN的36份P01文件中34份预测为cylinder，属于强烈但非由样本数量导致的预测偏置。
- 相同P01外层测试下，手工特征Logistic Regression文件级 Macro-F1为0.310、Balanced Accuracy为0.389；Extra Trees分别为0.363和0.444。
- 两个经典模型的P01 sphere召回率也均为0，说明P01本身存在明显的跨参与者shape域偏移；但CNN表现仍低于经典模型，因此当前CNN配置也需要改进。
- 幅值诊断显示P01的FCR/FCU/FDS平均RMS约为训练参与者平均值的66%/45%/60%，而EDC接近训练均值；通道幅值结构存在明显参与者差异。
- 结论：未发现标签数量或划分泄漏问题；主要问题是跨参与者信号域偏移，训练折全局逐通道z-score不足以消除该差异，且当前CNN倾向把P01映射到cylinder。
- 下一步建议优先对比保留通道相对关系的窗口级幅值归一化、训练时幅值增强/通道dropout，并将经典shape基线扩展到完整15折后再判断CNN相对价值。

### 2026-08-29：第一轮改进与三开发折结果

- 实现联合RMS窗口归一化、整体/逐通道幅值增强、高斯噪声、channel dropout、参与者×shape均衡采样、多尺度残差CNN、3名内部验证参与者和学习率衰减。
- 新增配置`configs/modeling_shape_cnn_improved_v1.json`；自动化测试扩展到16项并全部通过。
- 使用完全相同的P01–P03外层折分别运行原始CNN和改进CNN，确保公平对照。
- 原始CNN三折平均文件级Macro-F1为0.240、Balanced Accuracy为0.343。
- 改进CNN三折平均文件级Macro-F1为0.288、Balanced Accuracy为0.329；Macro-F1提高0.048，但Balanced Accuracy下降0.015。
- P01 Macro-F1提高0.053，P02提高0.129，P03下降0.039；改进方向有效但参与者间不稳定。
- P01不再几乎全部预测为cylinder，cuboid召回率从0提高到0.75；但P01 sphere召回仍为0，P03则转为偏向sphere。
- 改进模型每折约35–51秒，原始模型约8–16秒；复杂度增加尚未带来稳定的三类召回提升。
- 结论：第一轮改进部分成功，不直接进入完整15折；下一步通过消融分离归一化、增强、采样和网络结构的贡献。
- 详细方案、结果和分析见`docs/reports/phase_06_shape_cnn_improvement_v1.md`。

### 2026-08-29：受控消融实验

- 固定P01–P03外层折、小型CNN、3名内部验证参与者和训练参数，依次比较全局z-score、联合RMS、数据增强和均衡采样。
- A0全局z-score基准：平均Macro-F1 0.345，Balanced Accuracy 0.417。
- A1增加联合RMS：平均Macro-F1 0.374，Balanced Accuracy 0.445，为当前最佳。
- A2再增加当前增强组合：平均Macro-F1降至0.350，Balanced Accuracy降至0.371。
- A3再增加参与者×shape均衡采样：平均Macro-F1降至0.337，Balanced Accuracy降至0.359。
- 多尺度残差V1为0.288/0.329，现有证据不支持增加网络复杂度。
- 结论：保留联合RMS归一化；移除当前组合增强和替换式均衡采样；恢复小型三层CNN。
- 下一步冻结A1，在未参与本轮选择的P04–P06上进行额外确认实验，再决定是否启动完整15折。
- 完整消融表和分析见`docs/reports/phase_07_shape_cnn_ablation.md`。

### 2026-08-29：A1独立确认实验

- 冻结开发折最佳A1配置，在未参与选择的P04–P06上运行确认，并在相同折运行A0对照。
- A0确认三折平均Macro-F1 0.300、Balanced Accuracy 0.335。
- A1确认三折平均Macro-F1 0.250、Balanced Accuracy 0.325，未复现开发折优势。
- A1对P04显著改善（Macro-F1 +0.157），但对P05和P06分别下降0.120和0.188。
- 六折描述性平均：A0为0.323/0.376，A1为0.312/0.385；两项指标方向相反且差异很小。
- 结论：联合RMS对参与者的作用方向不一致，不能冻结A1作为完整15折最终配置；暂缓完整15折CNN。
- 下一步研究方向改为双表示输入：保留绝对幅值的原始标准化分支与联合RMS归一化分支，再做轻量融合，同时先分析归一化收益与参与者/手侧/尺寸的关系。

### 2026-08-29：固定50 mm Shape完整LOSO

- 按用户建议固定`size_mm=50`和`grip=SPH`，仅预测cuboid/cylinder/sphere，排除尺寸和抓握方式变化。
- 使用小型三层CNN、训练折逐通道z-score、3名内部验证参与者，不使用增强或均衡采样。
- 完成15折参与者级LOSO：5,857个窗口、89份文件、15名参与者；17项自动化测试全部通过。
- 参与者等权平均文件级Macro-F1 0.245、Balanced Accuracy 0.356。
- 89份文件合并Macro-F1 0.334、Balanced Accuracy 0.349、Accuracy 0.348，仅略高于三分类随机水平。
- 类别召回率：cuboid 0.167、cylinder 0.414、sphere 0.467；模型明显低估cuboid。
- P11表现最高（Macro-F1/Balanced Accuracy均0.667），P10为0，个体差异明显。
- 结论：固定50 mm没有显著改善跨参与者shape分类，尺寸混合不是此前低表现的主要原因；固定尺寸同时使每名参与者测试文件过少，估计方差增大。
- 详细结果见`docs/reports/phase_08_shape_cnn_fixed_50mm.md`。

### 2026-08-29：六个固定尺寸Shape扫描

- 使用与50 mm完全相同的设置，补充完成30、40、60、70、80 mm各自15折LOSO；合计新增75次训练。
- 30 mm表现最佳：参与者平均Macro-F1 0.474、Balanced Accuracy 0.556；合并文件Macro-F1 0.550、Balanced Accuracy 0.554。
- 40 mm次之：参与者平均0.415/0.511；合并文件0.497/0.503。
- 50、60、70 mm接近随机水平；合并Balanced Accuracy分别为0.349、0.356、0.317。
- 80 mm有所恢复：参与者平均Macro-F1 0.312、Balanced Accuracy 0.400。
- 30 mm的主要优势来自sphere召回率0.767；40 mm的cuboid召回率最高，为0.567。
- 结论：shape可分性明显依赖尺寸且并非单调变化；此前只测试50 mm会低估小尺寸条件下的识别能力。
- 下一步优先对30和40 mm做多随机种子重复及经典模型对照。
- 完整结果见`docs/reports/phase_09_shape_cnn_fixed_size_sweep.md`。

### 2026-08-29：六尺寸联合方案1–5

- 实现并逐一测试size embedding、多任务shape+序数size、size-specific heads、原始/联合RMS双表示、CNN+80维手工特征融合。
- P01–P03开发折中方案3最好（Macro-F1 0.381、Balanced Accuracy 0.431），方案4次之；方案1基本持平，方案2和5下降。
- 在P04–P06确认折中，方案3继续超过普通CNN（0.333/0.373对0.300/0.335），方案4未复现优势。
- 完成方案3剩余九折并合并15折：参与者平均Macro-F1 0.412、Balanced Accuracy 0.450；合并文件Macro-F1 0.445、Balanced Accuracy 0.447。
- 补齐普通CNN完整15折：参与者平均0.360/0.426；合并文件0.423/0.424。
- 方案3相对普通CNN提高：参与者平均Macro-F1 +0.052、Balanced Accuracy +0.023；合并Macro-F1 +0.022、Balanced Accuracy +0.024。
- 方案3当前最佳，但推理时必须已知size，且总体Balanced Accuracy 0.447仍属中等偏低。
- 下一步对普通CNN与方案3做3随机种子重复和参与者级配对差值Bootstrap。
- 详细报告见`docs/reports/phase_10_shape_cnn_strategies_1_to_5.md`。

### 2026-08-29：严格LOSO改进路线第1项——经典Baseline

- 在完全相同shape任务上完成LDA、Logistic Regression、Linear SVM、Extra Trees和Hist Gradient Boosting的15折参与者级LOSO。
- Extra Trees最佳：参与者平均Macro-F1 0.384、Balanced Accuracy 0.419；合并文件0.413/0.417。
- 当前size-specific CNN为0.412/0.450，合并0.445/0.447，四项均比Extra Trees高约0.028–0.032。
- 结论：CNN并不低于相同任务经典baseline；此前约0.68的baseline属于不同的抓握二分类任务。Shape任务本身的跨参与者可分性较低。
- Extra Trees确定为第5项概率集成的经典模型。
- 详细结果见`docs/reports/phase_11_shape_classic_baselines.md`。

### 2026-08-29：优化测试第1–2项

- 建立`docs/SHAPE_CNN_OPTIMIZATION_TEST_LIST.md`，统一严格LOSO和文件级评价规则。
- 文件级attention MIL完整15折为Macro-F1 0.379、Balanced Accuracy 0.412，低于500 ms size-specific CNN的0.412/0.450。
- 完成250/500/1000 ms窗口比较：250 ms为0.377/0.412，500 ms为0.412/0.450，1000 ms为0.375/0.414。
- 结论：保留500 ms；不保留当前文件级MIL。下一项进入抓握建立阶段+稳定阶段双阶段输入。
- 详细报告见`docs/reports/phase_12_shape_cnn_optimization_01_02.md`。

### 2026-08-29：优化测试第3–15项与当前最佳集成

- 双阶段输入、监督式对比学习、GroupNorm、原始波形+RMS包络、尺寸组专家均已完成15折，均未超过500 ms size-specific CNN。
- CORAL、参与者对抗训练、hand embedding、size×hand专用头、FiLM、label smoothing、时间平移和AdaBN按开发/确认规则预筛；没有方案在独立确认中稳定胜出。
- 同尺寸内MixUp是唯一通过开发与确认筛选的新增训练方案。完整15折Accuracy 0.4494、参与者平均Macro-F1 0.4177、Balanced Accuracy 0.4505；提升较小，作为集成成员保留。
- 原CNN、MixUp CNN与Extra Trees三模型等权概率集成达到Accuracy 0.4588、pooled Macro-F1 0.4534、Balanced Accuracy 0.4582；参与者平均Macro-F1/Balanced Accuracy为0.4192/0.4605，是当前全覆盖最佳。
- 在P01–P06选择集成权重没有超过预设等权方案在P07–P15的确认表现，因此不采用调参权重。
- 置信度拒识显示：coverage 80%时Accuracy 0.4731，60%时0.5000，50%时0.5281；该结果单独作为选择性分类能力报告，不与全覆盖准确率混淆。
- 详细表格、适用限制和分析见`docs/reports/phase_13_shape_cnn_optimization_03_15.md`。
- 补充随机种子20260830的P01–P03预筛：普通CNN为0.3810/0.4276，MixUp CNN为0.3547/0.3784；加入当前集成后开发折Accuracy和Macro-F1均明显下降，因此不补跑剩余折。

### 2026-08-29：下一轮项目17——参与者内80/20诊断

- 每名参与者按文件执行5折诊断，每折约80%训练、20%测试；按shape×size条件平衡分配，同一文件窗口不跨集合。
- 两次烟雾测试发现size-specific heads在单参与者小样本下会因每个尺寸头数据过少而失效；正式诊断改用参数共享的size embedding CNN和预先固定20 epoch。
- 完整15名参与者、534文件结果：pooled Accuracy 0.5655、Macro-F1 0.5664、Balanced Accuracy 0.5652；参与者等权分别为0.5649、0.5572、0.5635。
- 相对零校准LOSO最佳Accuracy 0.4588提高约10.7个百分点，证明个体校准有价值；但参与者内仍未达到70%，说明信号可分性和跨手差异也构成明显上限。
- 下一项进入LOSO 1/2/3-shot新参与者校准；完整分析见`docs/reports/phase_14_shape_cnn_next_optimization.md`。

### 2026-08-29：下一轮项目18——1/2/3-shot参与者校准

- 直接微调共享size embedding CNN分类相关参数在开发折略升、P04–P06确认折下降，存在明显负迁移。
- 增加无梯度更新的余弦最近原型分类；每类1/2/3份校准文件分别占用3/6/9份参与者文件，并从评价集合移除。
- 完整15名参与者中，3-shot原型法在剩余399文件达到Accuracy 0.4637、Macro-F1 0.4645、Balanced Accuracy 0.4632；相同文件零校准对照为0.4110/0.4135/0.4112。
- 3-shot带来约5.26个百分点净提升，但需要约25%的个人文件用于校准，绝对结果只略高于零校准三模型集成0.4588；部署允许校准时优先原型法，不推荐直接微调。
- 下一项进入原始波形+STFT双分支CNN。

### 2026-08-29：下一轮项目19——原始波形+STFT双分支

- 新增500 ms原始1D CNN与STFT幅度谱2D CNN双分支，拼接表示后使用size-specific heads。
- P01–P03预筛Macro-F1 0.3799、Balanced Accuracy 0.4221，均未超过相同折基线0.3809/0.4306。
- 按停止规则不扩展P04–P15；下一项进入仅训练参与者的同文件窗口自监督预训练。

### 2026-08-29：下一轮项目20——同文件窗口自监督预训练

- 每个LOSO折仅用拟合参与者进行10 epoch同文件窗口对比预训练，再执行size-specific shape监督训练。
- P01–P03预筛Macro-F1 0.3794、Balanced Accuracy 0.4099，低于相同折基线0.3809/0.4306。
- 同文件目标可能更偏向文件/参与者身份，未形成有效shape不变量；停止扩展，下一项测试feature-space MixStyle。

### 2026-08-29：下一轮项目21——feature-space MixStyle

- 训练期随机混合CNN全局特征统计，测试期关闭；其余设置与size-specific基线一致。
- P01–P03预筛Macro-F1 0.3336、Balanced Accuracy 0.3843，明显低于基线0.3809/0.4306。
- 停止扩展；下一项对3-shot原型校准固定校准文件执行额外随机种子复跑。

### 2026-08-30：下一轮项目22–23——三随机种子与最终融合

- 对3-shot原型校准固定每名参与者9份校准文件，完整运行训练种子20260829/20260830/20260831。
- 汇总时发现早期分批第一种子的局部折号导致校准文件不一致，废弃305文件交集结果并重跑完整第一种子；最终强制三个种子共享同一399文件。
- 三种子原型Accuracy为0.4586/0.4787/0.4687，均值0.4687、总体标准差0.0082；Macro-F1均值0.4688、标准差0.0070。
- 当前零校准三模型集成在同一399文件Accuracy 0.4687；三个原型平均为0.4737。
- 将零校准三模型集成和三个原型种子作为四个成员等权融合，达到Accuracy 0.5013、Macro-F1 0.4981、Balanced Accuracy 0.5008，为当前最高结果。
- 零校准部署仍保留534文件Accuracy 0.4588的原三模型集成；50.13%结果只适用于每名参与者提供9份校准文件的场景。
- 下一轮七项优化全部执行完毕，完整记录见`docs/reports/phase_14_shape_cnn_next_optimization.md`。

### 2026-08-30：统一12人训练/3人测试的grouped对比

- 在训练前冻结5个参与者组，每折固定12人训练、3人测试，P01–P15各测试一次。
- 经典模型、普通CNN、size-specific CNN、MixUp CNN和概率集成全部使用相同534个`SPH`文件及相同外层folds。
- CNN先从12名外层训练参与者中划出3人选择epoch，再重新初始化并用全部12人训练到该epoch，最后只评估3名外层测试参与者。
- Ordinary CNN为Accuracy 38.39%、Macro-F1 37.81%；size-specific CNN为41.57%/40.49%；size-specific MixUp CNN为43.07%/42.18%，是最佳单模型。
- Size-specific CNN + MixUp CNN + Extra Trees达到Accuracy 43.82%、Macro-F1 42.82%、Balanced Accuracy 43.74%，为最佳总体方案。
- 与原15折LOSO最佳集成相比，本轮Accuracy下降2.06个百分点、Macro-F1下降2.52个百分点。12/3 grouped split未自动提高准确率，跨参与者差异和测试组三人组合对结果影响明显。
- 详细分组、完整排名和分析见`docs/reports/phase_15_shape_grouped_12_train_3_test.md`。

### 2026-08-30：替代模型项目24–25——MiniROCKET与概率集成

- 固定与上一阶段相同的5个参与者级80%/20% folds和534文件；未使用15折LOSO或窗口随机划分。
- 5,000核MiniROCKET共享分类器达到Accuracy 44.19%、Macro-F1 43.44%；size-specific分类器达到44.19%/43.99%，成为新的最佳单模型。
- MiniROCKET size-specific + MixUp CNN + Extra Trees等权集成为Accuracy 44.38%、Macro-F1 44.02%、Balanced Accuracy 44.33%，成为当前统一80%/20%协议的最佳总体方案。
- MiniROCKET主要改善了cylinder识别，但不同测试参与者组的波动仍然明显。
- 轻量TCN＋size-specific MixUp完整5折为Accuracy 41.76%、Macro-F1 40.24%、BAcc 41.70%；模型明显偏向sphere，未超过基准，停止保留。
- sEMG版EEGNet＋size-specific MixUp为Accuracy 43.07%、Macro-F1 42.40%、BAcc 42.99%；与原MixUp CNN接近但未达到单模型保留门槛，保存概率供最终集成。
- 共享shape主头＋尺寸rank-8残差CNN为Accuracy 42.13%、Macro-F1 40.34%、BAcc 42.00%；cylinder recall降至18.75%，不保留。

### 2026-08-30：替代模型项目29–30——多种子与最终零校准融合

- size-specific MiniROCKET在固定534文件和5个12/3 folds上完成种子20260830/20260831/20260832复跑，Accuracy为44.19%/46.25%/44.38%，均值44.94%±0.93%；Macro-F1均值44.81%±0.96%。
- 46.25%是查看三个测试结果后得到的最高单次观测值，记录为种子敏感性上限，不将其作为无偏最终模型。
- 三种子MiniROCKET概率平均为Accuracy 44.01%、Macro-F1 43.89%、BAcc 43.97%；概率平均低于单模型指标均值，提示不同随机特征映射的概率校准和错误方向存在差异。
- 三个MiniROCKET种子、Size-specific MixUp CNN和Extra Trees五成员等权融合达到Accuracy 44.57%、Macro-F1 44.40%、BAcc 44.53%，相对原最佳总体分别提高0.75/1.58/0.80个百分点。
- 最终融合的cuboid/cylinder/sphere recall为41.90%/38.07%/53.63%；关键收益是cylinder相对原最佳总体提高9.09个百分点。
- 加入EEGNet或改成按模型系统等权均未继续提升，最终冻结五成员等权方案。
- 统一汇总验证28个候选结果全部覆盖相同534文件、15名参与者和5个外层fold；未使用15折LOSO或窗口级随机80%/20%。
- 完整记录见`docs/reports/phase_16_shape_alternative_models.md`。

### 2026-08-31：单CNN优化——知识蒸馏、InceptionTime与SWA

- 全部实验继续使用相同534个`SPH`文件和固定5个12人训练/3人测试fold，没有使用15折LOSO。
- 为避免间接测试泄漏，每个外层fold只用当前12名训练参与者重新拟合三个MiniROCKET、MixUp CNN和Extra Trees Teacher；没有直接复用全局OOF Teacher概率。
- 蒸馏损失为0.6×同尺寸MixUp交叉熵＋0.4×温度KL；温度2/3/4只在训练参与者内部选择。直接蒸馏为Accuracy 41.39%、Macro-F1 39.79%、BAcc 41.27%，cylinder recall降至21.02%，不保留。
- InceptionTime使用15/31/63/127并行卷积、残差连接和通道注意力，约49.96万参数；完整5折为Accuracy 40.82%、Macro-F1 40.63%、BAcc 40.77%，不保留。
- 蒸馏CNN＋SWA最终只保留一套权重，达到Accuracy 43.07%、Macro-F1 42.46%、BAcc 43.03%；相对原MixUp CNN的Macro-F1提高0.28个百分点，但Accuracy不变。
- SWA成为当前按Macro-F1最高的单CNN，但提升低于1个百分点门槛，不能认为已经显著突破。
- 统一汇总验证新增3个结果均为相同534文件、15名参与者和5个fold；完整报告见`docs/reports/phase_17_shape_single_cnn_optimization.md`。

### 2026-08-31：训练充分性诊断——120 epochs、Cosine与原CNN SWA

- 固定Size-specific MixUp CNN和相同534文件/5个12人训练3人测试fold，仅修改训练日程；没有使用15折LOSO。
- 完整训练120 epochs，最低选模epoch为10，Cosine学习率由1e-3降到1e-5；每个epoch保存训练与验证曲线。
- 不带蒸馏的SWA固定在第80–120 epoch平均权重，结束后重估BatchNorm，推理为单套CNN权重。
- 首种子SWA达到Accuracy 43.82%、Macro-F1 43.22%、BAcc 43.85%，相对原CNN提高0.75/1.04/0.87个百分点，因此触发三种子复跑。
- 三种子Cosine均值为Accuracy 42.95%±0.71%、Macro-F1 42.27%±0.77%；SWA均值为42.57%±1.07%/42.04%±1.13%。首种子提升没有稳定复现。
- 15个fold×seed的内部最佳epoch范围为11–103，原早停在部分fold偏早；但第120 epoch时训练文件Macro-F1几乎全部达到1.0，而验证Macro-F1只有约0.37–0.47，证明延长训练主要导致过拟合。
- 结论：准确率低不是单纯训练次数不足；不保留长训练/SWA为稳定新方案，不再继续盲目增加epochs。
- 完整报告见`docs/reports/phase_18_shape_cnn_training_sufficiency.md`。

### 2026-08-31：多组内部验证与Participant GroupDRO

- 固定相同534个`SPH`文件和5个12人训练/3人测试fold；每个外层fold的12名训练参与者再分成3个8人拟合/4人验证的内部fold。
- 仅使用多组Macro-F1均值减0.25倍标准差选epoch，首种子Accuracy 39.51%、Macro-F1 37.44%、BAcc 39.41%；cylinder recall降至21.02%，不扩展。
- 在同尺寸MixUp CNN上加入Participant GroupDRO，按训练参与者动态重加权损失；测试参与者不参与权重、归一化或epoch选择。
- GroupDRO三个种子Accuracy为45.51%/43.07%/44.57%，均值44.38%±1.00%；Macro-F1为45.39%/43.05%/43.87%，均值44.10%±0.97%。
- 相对原MixUp CNN三种子均值提高Accuracy 1.31 pp、Macro-F1 1.92 pp；cylinder recall均值提高11.55 pp，是主要收益来源。
- GroupDRO通过稳定性保留门槛，成为当前优先单CNN训练方案；45.51%只记为最高单次观测值，不代替三种子均值。
- 统一比较已验证41个候选均覆盖相同534文件、15名参与者和5个fold；详细报告见`docs/reports/phase_19_shape_cnn_multigroup_groupdro.md`。

### 2026-09-01：GroupDRO混淆矩阵、预测spread与正态性诊断

- 为固定种子20260830单CNN和三种子概率平均分别生成raw/normalized confusion matrix、predict-vs-true spread、正确类别概率violin图、直方图与logit Q–Q图。
- 三种子概率平均为Accuracy 44.76%、Macro-F1 44.55%、BAcc 44.72%；类别recall为43.58%/38.07%/52.51%。
- cuboid/cylinder/sphere原始正确类别概率的Shapiro p均小于0.05，不服从正态；logit变换后仅sphere未拒绝正态。
- one-vs-rest分数AUC分别为0.604/0.588/0.672，cylinder分离度最弱；当前主要问题是类别分布重叠，而不是缺少线性关系。
- shape为名义类别，不存在有意义的线性顺序；图中的0/1/2只用于显示spread，不报告线性回归指标。
- 完整分析见`docs/reports/phase_20_shape_groupdro_confusion_distribution.md`。
- 按无序分类任务重新生成推荐四面板图：归一化混淆矩阵、三输出概率分布、one-vs-rest ROC和参与者×类别Recall热力图；原0/1/2对角spread仅保留为说明性产物。

### 2026-09-02：Participant GroupDRO第一轮嵌套调参

- 保持相同534个`SPH`文件、固定5个12人训练/3人测试fold和种子20260830；外部测试参与者不参与选参。
- 在每个外层训练集内使用3折参与者互斥验证，搜索GroupDRO rate `{0.003, 0.01, 0.03}`与MixUp alpha `{0.1, 0.2, 0.4}`的9种组合，并联合选择epoch。
- 调参结果为Accuracy 44.01%、Macro-F1 43.20%、BAcc 43.92%，低于固定参数GroupDRO基线45.51%/45.39%/45.49%。
- cuboid和sphere recall分别提高7.26和2.79 pp，但cylinder recall下降14.77 pp至27.84%，是总体退化主因。
- 五折选择了四种不同组合，内部选择得分未显示与外部Macro-F1正相关；小样本内层验证对参与者组合较敏感。
- 未达到Accuracy `+0.5 pp`或Macro-F1 `+1.0 pp`的继续门槛，因此停止学习率、weight decay、dropout第二轮搜索及多种子扩展。
- 固定参数GroupDRO继续作为首选单CNN训练方法；完整记录见`docs/reports/phase_24_shape_groupdro_hyperparameter_tuning.md`。

### 2026-09-04：参与者×左右手独立CNN

- 将15名参与者的左右手完全拆开，形成30个独立任务；每组按文件执行5折80%/20%，共训练150个评估CNN。
- 同一文件窗口不跨训练与测试；采用共享size-embedding CNN、固定20 epochs，不使用在单人单手场景中无意义的GroupDRO。
- 文件级pooled Accuracy 65.73%、Macro-F1 65.76%、Balanced Accuracy 65.76%。
- 相对原参与者独立但双手合并CNN的56.55%/56.64%/56.52%，分别提高9.18/9.12/9.23 pp。
- 左手Accuracy 69.14%，右手62.26%；左右手配对检验`p=0.209`，不足以断言左手普遍更容易。
- 15名参与者中11名提高、4名下降；参与者配对Accuracy提升Wilcoxon `p=0.00585`，相同534文件exact McNemar `p=0.000202`。
- 拆手后cylinder Recall提高到70.45%，cuboid以56.42%成为主要短板；说明手侧域差异是重要误差来源，但不能解释P12等困难参与者的全部问题。
- 该结果需要目标参与者每只手约80%的标注数据，属于强个性化模型，不是零校准性能。完整记录见`docs/reports/phase_25_shape_participant_hand_specific_cnn.md`。

### 2026-09-04：参与者×手CNN全量过拟合审计

- 534个测试预测对应534个唯一文件，无重复；文件先划分再展开窗口，没有发现同文件窗口泄漏。
- 20 epochs首种子训练文件Accuracy 93.26%、测试65.73%，差距27.53 pp；150折中69.33%的模型训练文件Accuracy达到100%。
- 5/20/40/80 epochs测试Accuracy为56.37%/65.73%/68.91%/71.16%，训练Accuracy为80.20%/93.26%/95.88%/96.86%。
- 确认小样本容量过拟合存在，但截至80 epochs没有出现测试性能随训练轮数增加而下降，因此20 epochs并非已证实的训练过度点。
- 20 epochs三种子Accuracy均值66.29%±0.68%，Macro-F1 66.36%±0.72%，训练—测试差距均值26.94%±0.61%；结果和过拟合现象均稳定。
- 29/30个参与者×手组合在同一日期采集，采集跨度中位数约33分钟，无法验证跨天重新佩戴电极后的泛化。
- 完整审计见`docs/reports/phase_26_shape_participant_hand_overfitting_audit.md`。

### 2026-09-04：80 epochs三随机种子复验

- 在不改变534个文件、30个参与者×手任务、文件级5折80%/20%或模型结构的前提下，将训练轮数固定为80，并运行种子20260829/30/31。
- 三个种子的测试Accuracy为71.16%/71.54%/71.91%，均值71.54%±0.37%；Macro-F1均值71.50%±0.37%。
- 相对各自同种子20-epoch结果，Accuracy分别提高5.43/4.49/5.81 pp，平均提高5.24±0.68 pp，没有随机种子下降。
- 80 epochs平均训练Accuracy为96.38%，训练—测试差距仍有24.84±0.95 pp，因此小样本过拟合依旧明确；但差距小于20 epochs的26.94 pp，没有证据表明训练到80轮加重了测试泛化问题。
- 文件级成对比较的精确McNemar p值为0.018/0.053/0.009；提升方向一致，第二个种子单独看略高于0.05。
- 80 epochs可作为当前同session个性化协议的新候选设置，但最初由首种子epoch趋势选出，且没有跨session外部验证，不能解释为完全无偏的最终部署性能。

### 2026-09-04：P00原始数据处理与左右手单次训练

- 更正参与者为原始数据中的真实`P00`；该参与者原本标记为pilot，未进入正式P01–P15分段和建模。
- 独立处理60个HDF5：全部可读且无NaN/Inf/恒定通道；常规QC warning仅因ChannelName为空。
- 通过与正式数据相同的逻辑通道`5/7/13/15`，显式恢复为EDC/FCR/FDS/FCU顺序。滤波后谐波噪声、量程和hold/rest分离均通过阈值。
- 生成300个周期；shape任务所用36个SPH文件、180个周期全部pass，共2,501个500 ms窗口。
- 左右手分别训练一次80 epochs CNN：左手15/3文件划分，测试Accuracy 33.33%、Macro-F1 16.67%；右手14/4划分，Accuracy 75.00%、Macro-F1 77.78%。
- 合并7个测试文件Accuracy 57.14%、Macro-F1 55.56%；两手训练Accuracy均为100%，左手明显过拟合。
- 单次测试集很小，结果只能描述本次划分；完整记录见`docs/reports/phase_28_shape_P00_raw_processing_single_split.md`。

### 2026-09-07：P16＋P17训练、P00测试的跨session CNN

- 确认P16、P17、P00是同一名真实参与者的三个采集session；P16/P17采集日期分别为2026-08-31和2026-09-04，P00为2026-06-29。
- 数据目录检查发现`Data/Bipolar/P16`中嵌套了一套P16和一套P17副本；合计120个多余路径。训练manifest只使用规范P16/P17各60文件，未删除原始副本。
- P16/P17规范数据共120文件全部通过QC；本次使用的72个训练SPH文件和36个P00测试SPH文件全部通过分段。
- 左右手分别训练size-embedding CNN，P16＋P17共36文件/手训练，P00共18文件/手完整留出测试；归一化仅使用训练session，固定80 epochs。
- 三种子合并Accuracy为38.89%/38.89%/30.56%，均值36.11%±4.81%；Macro-F1均值31.50%±2.52%。
- 最好单次seed 20260908为Accuracy 38.89%、Macro-F1 34.26%；cuboid/cylinder/sphere Recall为41.67%/8.33%/66.67%，cylinder跨session迁移几乎失败。
- 左手训练Accuracy始终100%而测试均值40.74%，右手训练Accuracy在41.67%–86.11%之间波动，分别表现出跨session过拟合与优化不稳定。
- 信号QC未发现坏文件；预处理后通道RMS在三个session之间存在明显漂移，结果主要指向重新佩戴电极后的session domain shift。
- 完整记录见`docs/reports/phase_29_P16_P17_train_P00_cross_session_shape.md`。

### 2026-09-07：跨session early stopping

- 为P16＋P17 → P00实验加入双向跨session早停：P16训练/P17验证与P17训练/P16验证，使用两方向文件级Macro-F1均值选epoch；P00完全不参与选择。
- 最小选择epoch为5、patience为10、min delta为1e-4、最大上限80 epochs；选好epoch后用完整P16＋P17从头训练最终模型。
- 三种子左手选出8–18 epochs，右手6–15 epochs；早停均在16–28 epochs触发。
- 测试Accuracy为33.33%/36.11%/36.11%，均值35.19%±1.60%；Macro-F1均值30.02%±1.94%。
- 相对固定80 epochs，Accuracy下降0.93 pp、Macro-F1下降1.48 pp；训练—测试Accuracy差距由46.30 pp降至25.46 pp。
- 差距缩小主要来自训练Accuracy下降，属于偏保守早停/欠拟合，而非P00泛化改善；早停实现保留，但当前不替换固定80 epochs性能基线。
- 完整记录见`docs/reports/phase_30_P16_P17_cross_session_early_stopping.md`。

### 2026-09-07：跨session优化方案逐项测试

- 在固定P16＋P17训练、P00测试、左右手独立和三随机种子协议下，依次测试输入归一化、session增强、平衡采样、GroupNorm、小模型正则化、经典模型、MiniROCKET、CORAL和群体预训练。
- 逐通道Robust Scaling是主要突破：Accuracy由36.11%±4.81%提高到49.07%±1.60%，Macro-F1由31.50%提高到40.62%。
- Robust＋GroupNorm进一步达到Accuracy 50.00%±2.78%、Macro-F1 41.31%±4.62%，成为当前Accuracy最佳方案；单次最高52.78%仅作为观测上限。
- 联合RMS、逐通道RMS、强session增强、带放回平衡采样、半宽正则化CNN和CORAL均下降，不保留。
- 五类手工特征经典模型最佳仅38.89%；MiniROCKET shared稳定为47.22%，size-specific Macro-F1为43.13%±7.06%，可作为类别均衡备选。
- P01–P15预训练后P16/P17微调为46.30%±1.60%，未超过从头训练；cylinder仍失败。
- Robust＋GroupNorm早停出现55.56%单次高分，但三种子均值47.22%±10.02%，波动过大，不保留。
- 当前最佳CNN的平均Recall为cuboid 19.44%、cylinder 33.33%、sphere 97.22%；50% Accuracy主要由sphere贡献，仍未实现稳定三类分离。
- P00已被反复用于方案比较，后续应视为开发测试集；严谨的下一步是冻结方案并采集P18作为一次性最终测试。
- 完整记录见`docs/reports/phase_31_cross_session_sequential_optimization.md`。

### 2026-09-07：P00＋P16训练、P17测试

- 使用当前最佳逐通道Robust＋GroupNorm size-embedding CNN，左右手独立、固定80 epochs，完成三个随机种子。
- 合并Accuracy为55.56%/55.56%/63.89%，均值58.33%±4.81%；Macro-F1为47.89%±3.49%。
- 左手Accuracy 59.26%±3.21%，右手57.41%±8.49%；训练Accuracy分别为92.59%和88.89%。
- 三种子平均cuboid/cylinder/sphere Recall为0.00%/88.89%/86.11%；三个模型均完全不预测cuboid。
- 相比P16＋P17→P00，Accuracy提高8.33 pp、Macro-F1提高6.58 pp，但提升来自cylinder，不能解释为三类整体改善。
- P17全部文件此前已通过QC/分段；目前更像shape相关的session shift，而非文件损坏。
- 完整记录见`docs/reports/phase_32_P00_P16_train_P17_cross_session_shape.md`。

### 2026-09-07：P00 / P16 / P17跨session数据可视化

- 对同一人的三个session采用相同SPH清洗结果，以文件内稳定抓握窗口的80特征中位数作为统计单位，共108个严格配对文件。
- 相同hand×shape×size条件留一验证的session识别Accuracy达到97.22%，而两session训练、一session测试的线性shape诊断仅46.30%。
- 同shape跨session特征距离中位数为8.462，同session跨shape为6.048；session距离是shape距离的1.40倍。
- 绝对幅值、通道比例/相关性、频谱和时间事件特征单独识别session均达到81.48%–96.30%，证明偏移不是简单统一增益。
- P17-cuboid在历史session质心中最接近P16-cylinder，但受强session shift影响，不能据此单独判定标签错误。
- 结论：跨session域偏移已得到定量确认，是当前shape准确率的主要瓶颈；详细报告见`docs/reports/phase_33_P00_P16_P17_cross_session_data_visualization.md`。

### 2026-09-08：不增加数据的shape特征优化

- 在相同跨session协议下新增onset、transition、early-hold和late-hold阶段CNN。transition在P16＋P17→P00为50.93%±1.60%，但反方向也只有50.93%±3.21%，未稳定超过稳定段CNN。
- 周期静息RMS参考归一化在两个方向分别为44.44%和53.70%，均下降，说明域偏移不是单一幅值增益。
- 跨session shape＋size监督对比学习在两个方向分别为49.07%±4.24%和50.93%±8.93%，均未提升且方向B波动明显增大。
- 新增稳定段Riemannian协方差和起点后1 s的transition dynamics文件级特征。Transition dynamics＋Logistic在两个方向均达到58.33% Accuracy，两方向平均Macro-F1 55.59%，成为方向稳定性最好的候选。
- 协方差＋transition RBF-SVM在P00达到63.89% Accuracy、64.42% Macro-F1且三类Recall均不低于50%，但在P17只有50.00%，只记录为探索性单方向上限。
- 稳定CNN与transition Logistic固定1:1融合在P17达到61.11%±0.00% Accuracy、57.73%±1.77% Macro-F1，在P00则为50.00%±2.78%/42.35%±5.62%，互补效果不够稳定。
- 完整记录见`docs/reports/phase_34_existing_data_shape_feature_optimization.md`。
