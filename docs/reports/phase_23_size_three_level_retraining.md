# Phase 23：Size小/中/大三档重新训练

## 结论

将六个尺寸合并为`30/40=小、50/60=中、70/80=大`后，使用三档标签重新训练取得了明显高于六档任务的结果。

- 最佳单模型：Logistic Regression，Accuracy 47.19%、Macro-F1 46.15%。
- 最佳CNN：CE+Ordinal+Huber联合CNN，Accuracy 46.25%、Macro-F1 44.92%。
- 最高Accuracy：Logistic+联合CNN等权概率融合，Accuracy 47.38%、Macro-F1 45.92%。

相较六档最佳24.16% Accuracy，三档Accuracy接近翻倍，但不能直接解释为模型信息量翻倍，因为任务类别数从6降到3，随机基准也从16.67%提高到33.33%。

## 数据与协议

- 534个`SPH`文件、15名参与者、35,376个500 ms窗口。
- 固定参与者级5折，每折12人训练、3人测试。
- 五折、文件集合、窗口和内部验证参与者选择规则与此前size实验一致。
- 所有模型在三档标签上重新拟合；不是只对六档输出做后处理。
- CNN Huber辅助头仍学习30–80 mm原始数值，最终部署头只输出小/中/大。

## CNN结果

| 模型 | Accuracy | Macro-F1 | BAcc | 平均组误差 | 大↔小错误 |
|---|---:|---:|---:|---:|---:|
| Softmax | 43.82% | 42.04% | 43.88% | 0.717 | 15.54% |
| Ordinal | 44.38% | 42.60% | 44.47% | 0.700 | 14.42% |
| Hybrid | **46.25%** | **44.92%** | **46.31%** | **0.669** | **13.11%** |
| Hybrid+GroupDRO | 44.38% | 41.92% | 44.46% | 0.715 | 15.92% |

联合CNN相对Softmax的Accuracy提高2.43个百分点。Ordinal和毫米回归辅助监督能够减少大跨度错误；GroupDRO没有提升。

## 经典模型结果

| 模型 | Accuracy | Macro-F1 | BAcc | 中类Recall |
|---|---:|---:|---:|---:|
| LDA | 46.63% | 45.83% | 46.69% | 28.49% |
| Logistic Regression | **47.19%** | **46.15%** | **47.26%** | 27.93% |
| Linear SVM | 46.44% | 44.76% | 46.52% | 22.91% |
| Extra Trees | 42.13% | 41.85% | 42.17% | **32.96%** |
| Hist Gradient Boosting | 42.51% | 42.05% | 42.56% | 30.17% |

经典线性模型继续优于树模型和单CNN。三档重训Logistic相对未重训Linear SVR三档映射提高约0.56个百分点Accuracy和0.32个百分点Macro-F1。

## 融合结果

Logistic与联合CNN等权概率融合：

- Accuracy：47.38%；
- Macro-F1：45.92%；
- Balanced Accuracy：47.45%；
- 大↔小错误：13.86%。

融合的Accuracy比Logistic高0.19个百分点，但Macro-F1低0.23个百分点。差异很小，暂不作显著性优胜结论。

## 混淆与限制

Logistic混淆矩阵：

```text
             Pred小  Pred中  Pred大
True小          110     28      39
True中           65     50      64
True大           40     46      92
```

中类Recall仅27.93%，仍是主要短板。虽然三类文件数量接近平衡，但50/60 mm的肌电模式在参与者之间会向小或大两侧漂移。下一步应优先研究中类边界和参与者幅值校准，而不是继续增加网络深度。

## 一致性审计

- 四个CNN、五个经典模型和融合结果均覆盖同一534文件。
- 所有模型包含fold 1–5，训练/测试参与者零交叉。
- 文件标签、fold和融合成员预测逐文件一致性检查通过。
- 28项单元测试全部通过。

## 产物

- CNN训练：`src/semg_pipeline/run_size_three_level_cnn_grouped.py`
- 经典训练：`src/semg_pipeline/run_size_three_level_classic_grouped.py`
- 融合计算：`src/semg_pipeline/evaluate_size_three_level_ensemble.py`
- CNN结果：`artifacts/modeling/size_three_level_cnn_grouped_12_3/`
- 经典结果：`artifacts/modeling/size_three_level_classic_grouped_12_3/`
- 融合结果：`artifacts/modeling/size_three_level_ensemble_12_3/`
