# Shape经典模型15折Baseline报告

日期：2026-08-29

## 1. 任务与验证

- 任务与CNN完全一致：仅SPH抓握，包含六种尺寸，预测cuboid/cylinder/sphere。
- 输入：相同500 ms窗口的80维手工sEMG特征。
- 外层：15折参与者级LOSO。
- 内部：每折使用3名训练参与者选择候选参数，之后在全部14名外层训练参与者上重拟合。
- 评价：文件级Macro-F1和Balanced Accuracy。

## 2. 结果

| 模型 | 参与者平均Macro-F1 | 参与者平均Balanced Accuracy | 合并Macro-F1 | 合并Balanced Accuracy |
|---|---:|---:|---:|---:|
| LDA | 0.358 | 0.402 | 0.401 | 0.401 |
| Logistic Regression | 0.351 | 0.398 | 0.395 | 0.397 |
| Linear SVM | 0.346 | 0.397 | 0.393 | 0.395 |
| Extra Trees | **0.384** | **0.419** | **0.413** | **0.417** |
| Hist Gradient Boosting | 0.370 | 0.408 | 0.402 | 0.406 |

Extra Trees是最佳经典baseline，但当前最佳size-specific CNN仍更高：

- 参与者平均Macro-F1：CNN 0.412，对Extra Trees 0.384，差值+0.028。
- 参与者平均Balanced Accuracy：CNN 0.450，对Extra Trees 0.419，差值+0.031。
- 合并Macro-F1：CNN 0.445，对Extra Trees 0.413，差值+0.032。
- 合并Balanced Accuracy：CNN 0.447，对Extra Trees 0.417，差值+0.030。

## 3. 结论

在完全相同shape任务和严格LOSO下，经典模型也只有约0.40–0.42 Balanced Accuracy，说明任务本身的跨参与者可分性是主要瓶颈。当前size-specific CNN并非低于经典baseline，而是稳定高出约0.03，但绝对表现仍有限。

最佳经典模型Extra Trees将作为后续CNN概率集成对象。

## 4. 产物

- `artifacts/modeling/shape_classic_baselines/summary.json`
- `artifacts/modeling/shape_classic_baselines/fold_metrics.csv`
- `artifacts/modeling/shape_classic_baselines/file_predictions.csv`
