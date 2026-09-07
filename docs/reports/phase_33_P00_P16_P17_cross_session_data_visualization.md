# Phase 33：P00 / P16 / P17 跨 Session 数据可视化与可分性诊断

## 1. 目的

P00、P16、P17 是同一名真实参与者在三个日期采集的数据。本阶段不继续调 CNN，而是直接回答两个问题：

1. 同一动作条件下，三个 session 的 sEMG 分布是否一致；
2. 当前 shape 准确率上不去，是否可能是 session 差异大于 shape 差异。

本分析只使用与 shape 模型相同的 `SPH` 抓握数据，不混入 `CYL` 抓握。

## 2. 数据处理与统计单位

输入为已经完成质量检查、20–450 Hz 带通、50 Hz 及其谐波陷波、稳定抓握段检测和特征提取的数据：

- P00、P16、P17 各 36 个 SPH 文件；
- 每个 session 均为 2 只手 × 3 个 shape × 6 个 size；
- 共 108 个严格条件配对文件；
- 原始特征表共 12,528 个窗口，其中本分析使用 7,522 个 SPH 窗口；窗口为 500 ms、步长为 250 ms；
- 每个文件内所有稳定抓握窗口的 80 个特征取中位数，得到 108 个文件级样本。

采用文件级中位数，是为了避免把同一文件中高度相关的重叠窗口错误当成大量独立样本。绝对幅值类特征先做 `log1p`，然后对 80 个特征做 robust scaling，供 PCA 和距离比较使用。

## 3. 主要可视化结果

### 3.1 幅值、频谱和通道贡献

三个 session 的总体幅值存在有方向的变化：

| Session | EDC RMS | FCR RMS | FDS RMS | FCU RMS |
|---|---:|---:|---:|---:|
| P00 | 64.83 μV | 20.65 μV | 56.37 μV | 46.17 μV |
| P16 | 52.95 μV | 18.22 μV | 54.29 μV | 45.60 μV |
| P17 | 42.47 μV | 19.67 μV | 36.11 μV | 29.21 μV |

从 P00 到 P17，EDC、FDS、FCU 的文件级中位 RMS 分别下降约 35%、36% 和 37%，但 FCR 只下降约 5%。这不是四个通道统一乘上一个增益，而是通道间比例也发生变化。

通道 RMS 占比也改变：

- P00：EDC/FCR/FDS/FCU = 0.34/0.11/0.30/0.25；
- P16：0.30/0.11/0.32/0.27；
- P17：0.33/0.15/0.29/0.22。

频域也有漂移。例如 FCU 中位频率为 P00 83 Hz、P16 68 Hz、P17 74 Hz；FDS 为 80.5/71/68 Hz。因此 session 差异并非只存在于绝对幅值。

图：`artifacts/analysis/p00_p16_p17_cross_session/session_feature_overview.png`

### 3.2 相同条件下的 size–RMS 曲线

把 hand、shape、size 全部对齐后，三个 session 的曲线仍不能重合。P17 在多数条件下的幅值低于 P00，尤其左手 sphere、右手 cylinder/sphere；不同 size 下的变化趋势也不总是平行。

这意味着简单做“每个 session 乘一个固定系数”无法完全修复分布偏移。

图：`artifacts/analysis/p00_p16_p17_cross_session/condition_matched_rms_profiles.png`

### 3.3 PCA 和特征距离

前两个 PCA 主成分解释 54.67% 的文件级特征方差。按 session 着色时能看到明显的 session 聚集；按 shape 着色时三类重叠更多。

在相同 hand、shape、size 条件下计算跨 session 距离，并与相同 session、hand、size 下的跨 shape 距离比较：

| 距离类型 | 中位数 | 均值 |
|---|---:|---:|
| 同 shape、跨 session | 8.462 | 8.493 |
| 同 session、跨 shape | 6.048 | 6.532 |

跨 session 距离中位数是跨 shape 距离的 **1.40 倍**。也就是说，在当前 80 维特征空间中，“换一次采集”带来的变化通常比“换一个形状”更大。

图：`artifacts/analysis/p00_p16_p17_cross_session/session_shape_embedding_and_distances.png`

## 4. 可分性诊断

这里使用正则化 Logistic Regression 作为诊断探针，不把它当作新的最佳 shape 模型。

### 4.1 Session 是否容易识别

每次留出一个完整的 hand × shape × size 条件，同时用其余条件训练 session 分类器。测试条件在训练中没有出现，但三个 session 均有相同的条件覆盖。

- Session 三分类 Accuracy / Balanced Accuracy：**97.22%**；
- 随机水平：33.33%；
- 混淆矩阵：P00 36/36 正确，P16 34/36 正确，P17 35/36 正确。

这说明数据中存在非常稳定且容易被模型利用的 session 指纹。

### 4.2 Shape 跨 session 是否容易识别

每次完整留出一个 session，用另外两个 session 训练 shape 分类器：

| 测试 Session | Accuracy |
|---|---:|
| P00 | 36.11% |
| P16 | 50.00% |
| P17 | 52.78% |
| 合并 | **46.30%** |

该诊断与之前 CNN 的结论一致：模型容易识别采集批次，但跨批次 shape 信息弱且不稳定。

### 4.3 哪些特征包含 Session 信息

| 特征组 | 特征数 | Session Accuracy | Shape LOSO Accuracy |
|---|---:|---:|---:|
| 全部特征 | 80 | 97.22% | 46.30% |
| 绝对幅值 | 24 | 81.48% | 45.37% |
| 通道比例/相关性 | 16 | 94.44% | 37.96% |
| 频谱形状 | 28 | 96.30% | 44.44% |
| 时间事件特征 | 12 | 87.96% | 47.22% |

Session 信息并不只来自整体幅值。即使只看通道比例或频谱，也几乎可以识别 session。因此仅做 RMS 归一化无法消除问题；这也解释了之前逐通道 Robust Scaling 有明显收益，但仍不能把准确率稳定推高。

## 5. P17 Cuboid 专项观察

在 robust-scaled 80 维空间中，P17-cuboid 的质心与历史 session 质心的最近邻为：

1. P16-cylinder：3.704；
2. P16-sphere：4.137；
3. P16-cuboid：4.343；
4. P00-cuboid：5.368。

这与 P00＋P16→P17 CNN 完全不预测 cuboid 的现象方向一致：P17 cuboid 没有稳定贴近旧 session 的 cuboid 区域。

但这 **不能单独证明 P17 标签错误**。由于 session 偏移本身很强，质心错位可能来自电极重新佩戴、阻抗、用力方式、手腕姿态或动作执行差异。需要结合实验记录或视频人工核对 P17 cuboid 才能确认标签/动作问题。

## 6. 可以确认与不能确认的内容

可以较有把握地确认：

- 数据文件结构完整，108 个 SPH 条件严格配对；
- 低准确率不是简单由类别数量不平衡造成；
- session domain shift 是当前跨 session shape 分类的主要瓶颈；
- 偏移同时存在于幅值、通道比例、频谱和时间事件特征；
- 继续单纯增加 epochs 或 CNN 容量不太可能解决这一问题。

目前不能确认：

- 不能只凭统计图判定某个文件标签错误；
- 不能区分偏移究竟主要来自电极位置、皮肤阻抗、用力、姿态还是动作执行；
- 只有同一人的 3 个 session，无法估计更广泛人群中的跨 session 规律；
- P00 和 P17 已用于开发分析，不能再作为完全未见的最终测试集。

## 7. 建议的下一步

1. 人工复核 P17 的 12 个 cuboid SPH 文件，重点核对动作、物体、手侧和标签；
2. 新采集 P18 时记录电极位置照片/标记、阻抗、手腕姿态与目标握力；
3. 冻结当前 Robust＋GroupNorm CNN，在 P18 上做一次性无偏测试；
4. 另开协议测试少量校准：每只手每类 1–3 个标注文件，用于 session-specific affine/adapter 校准；
5. 如果坚持零校准，优先研究以 session 不变表征为目标的跨多 session 训练，而不是继续扩大 CNN。

## 8. 产物

- 分析脚本：`src/semg_pipeline/plot_cross_session_diagnostics.py`
- 汇总指标：`artifacts/analysis/p00_p16_p17_cross_session/summary.json`
- 文件级特征：`artifacts/analysis/p00_p16_p17_cross_session/file_level_features.csv`
- Session 汇总：`artifacts/analysis/p00_p16_p17_cross_session/session_summary.csv`
- 特征组可分性：`artifacts/analysis/p00_p16_p17_cross_session/feature_group_separability.csv`
- 配对距离：`artifacts/analysis/p00_p16_p17_cross_session/matched_feature_distances.csv`
- P17 cuboid 最近质心：`artifacts/analysis/p00_p16_p17_cross_session/p17_cuboid_nearest_centroids.csv`
- 三张主图：`session_feature_overview.png`、`session_shape_embedding_and_distances.png`、`condition_matched_rms_profiles.png`
