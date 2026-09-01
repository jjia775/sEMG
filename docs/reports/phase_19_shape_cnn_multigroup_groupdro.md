# Shape CNN多组内部验证与Participant GroupDRO

创建日期：2026-08-31  
任务：仅`SPH`抓握、六种已知size，预测cuboid/cylinder/sphere。  
外层协议：固定5个参与者级fold，每折12人训练、3人测试，共534文件。  
目标：改善单一内部验证组选epoch的不稳定性，并降低CNN对容易参与者的过度拟合。

## 1. 数据与泄漏控制

- 外层fold继续使用`configs/shape_grouped_12_train_3_test.json`，没有改回15折LOSO，也没有使用窗口随机80/20划分。
- 每个外层fold的12名训练参与者被分成3个内部fold；每次8人拟合、4人验证，12人各验证一次。
- 外层3名测试参与者不参与归一化、epoch选择、GroupDRO权重更新或训练。
- 最终模型在选定epoch后重新初始化，并使用全部12名外层训练参与者训练。
- 三个GroupDRO种子均覆盖相同534个唯一文件、15名参与者和5个外层fold，真实标签及文件顺序完全一致。

本轮属于在已经反复使用的固定外层fold上的探索性优化。结果可用于同协议模型比较，但若用于论文最终无偏估计，仍应预留未参与模型搜索的确认集或重新进行完整嵌套评估。

## 2. 方法

### 2.1 多组内部验证

基础模型仍为Size-specific MixUp CNN。三个内部fold各训练45 epochs，对每个epoch计算文件级Macro-F1，选择规则为：

```text
selection_score = mean(inner Macro-F1) - 0.25 × std(inner Macro-F1)
```

最少选择第5 epoch。该规则同时奖励平均性能和跨内部参与者组稳定性。

### 2.2 Participant GroupDRO

GroupDRO保持相同CNN、同尺寸MixUp和多组内部验证，只改变训练损失：

- 每个batch分别计算各训练参与者的MixUp交叉熵；
- 高损失参与者的权重按指数方式上调，更新率为0.01；
- 优化动态加权后的参与者组平均损失；
- MixUp样本的两部分标签损失分别归属于各自来源参与者；
- 每个外层fold重新初始化参与者权重，测试参与者始终没有权重。

最终参与者最大权重约为0.15–0.29，没有退化为只拟合单个参与者。

## 3. 结果

### 3.1 仅使用多组内部验证

首种子完整五折结果：

| 模型 | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---:|---:|---:|
| 原Size-specific MixUp CNN | 43.07% | 42.18% | 42.98% |
| 多组内部验证MixUp CNN | 39.51% | 37.44% | 39.41% |

所选epoch为32/18/12/17/20。该方法使训练明显偏向sphere：sphere recall为64.25%，cylinder recall仅21.02%。相对原CNN下降3.56个Accuracy百分点和4.74个Macro-F1百分点，因此按停止规则不扩展另外两个种子。

### 3.2 GroupDRO三随机种子

| 种子 | Accuracy | Macro-F1 | Balanced Accuracy | 所选epoch（fold 1–5） |
|---:|---:|---:|---:|---|
| 20260830 | **45.51%** | **45.39%** | **45.49%** | 18/5/37/9/31 |
| 20260831 | 43.07% | 43.05% | 43.05% | 30/12/13/23/30 |
| 20260832 | 44.57% | 43.87% | 44.51% | 14/30/9/7/21 |
| **均值±总体标准差** | **44.38%±1.00%** | **44.10%±0.97%** | **44.35%±1.00%** | — |

相对原MixUp CNN，三种子均值提高：

- Accuracy：+1.31个百分点；
- Macro-F1：+1.92个百分点；
- Balanced Accuracy：+1.37个百分点。

预设保留门槛为三种子平均Accuracy至少提高0.5个百分点，或Macro-F1至少提高1.0个百分点；GroupDRO两项均通过。

### 3.3 类别召回

| 模型 | cuboid | cylinder | sphere |
|---|---:|---:|---:|
| 原MixUp CNN | 45.25% | 26.70% | 56.98% |
| GroupDRO三种子均值 | 41.71% | **38.26%** | 53.07% |
| 差值 | -3.54 pp | **+11.55 pp** | -3.91 pp |

主要收益来自cylinder召回显著提高，代价是cuboid和sphere小幅下降。由于原CNN最主要的错误正是cylinder召回不足，这一交换提高了Macro-F1和类别均衡性。

## 4. 结果分析

1. 单纯让内部验证更稳定没有提升外层泛化。内部训练参与者上的平均最佳epoch，与三名新参与者的最佳方向仍可能不一致。
2. GroupDRO比改变epoch选择更有效，说明瓶颈的一部分来自参与者难度不均：普通经验风险最小化容易由“容易参与者”的大量窗口主导。
3. GroupDRO仍有约1个百分点的种子标准差，且fold 1、3、5波动明显。45.51%是最高单次观测值，不应替代三种子均值作为主结论。
4. 三种子均值44.38%/44.10%已经是稳定提升的单CNN训练方案，但仍略低于五成员稳健融合的44.57%/44.40%；其优势是推理时只需一个CNN。
5. 三种子均值描述训练方法的预期表现，不等于把三个模型融合成一个部署模型。若部署单模型，应事先固定随机种子并独立确认；不能事后选择最高测试种子。

## 5. 结论与下一项

- 保留Participant GroupDRO作为当前优先单CNN训练方案。
- 不保留“仅多组内部验证”的普通MixUp结果。
- 下一项按计划测试：仅使用每个外层fold的12名训练参与者进行`CYL+SPH`双抓握预训练，再在`SPH` shape任务上微调；所有外层测试参与者的`CYL`和`SPH`文件都必须排除。
- 后续再测试窗口＋周期＋文件联合损失，并只组合已通过门槛的方案。

## 6. 产物

- 训练入口：`src/semg_pipeline/run_shape_cnn_groupdro_grouped.py`
- 多种子汇总：`src/semg_pipeline/summarize_shape_groupdro.py`
- 种子20260830：`artifacts/modeling/shape_cnn_multigroup_groupdro_12_3/`
- 种子20260831：`artifacts/modeling/shape_cnn_multigroup_groupdro_12_3_seed_20260831/`
- 种子20260832：`artifacts/modeling/shape_cnn_multigroup_groupdro_12_3_seed_20260832/`
- 三种子汇总：`artifacts/modeling/shape_cnn_multigroup_groupdro_summary/`
- 统一比较：`artifacts/modeling/shape_grouped_12_3_comparison/`，现已验证41个候选结果。
