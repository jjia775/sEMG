# Shape CNN优化测试第1–2项报告

日期：2026-08-29

## 1. 统一基准

- 严格15折参与者级LOSO。
- 当前最佳：500 ms size-specific CNN，参与者平均Macro-F1 0.412、Balanced Accuracy 0.450。
- 最佳经典模型Extra Trees：0.384/0.419。

## 2. 文件级多实例学习

模型将同一文件约60多个500 ms窗口分别编码，通过可学习attention pooling形成文件表示，再使用size-specific分类头直接优化文件级交叉熵。

结果：

- 参与者平均Accuracy：0.412。
- 参与者平均Macro-F1：0.379。
- 参与者平均Balanced Accuracy：0.412。
- 合并文件Accuracy：0.412。
- 合并Macro-F1：0.408。
- 合并Balanced Accuracy：0.412。
- cuboid/cylinder/sphere召回率：0.330/0.369/0.536。

文件级MIL没有提高结果。可能原因是534个文件对attention模型仍然偏少，而且一次将高度相似窗口聚合后，有效训练样本从35,376个窗口减少到534个文件。当前实现不保留。

## 3. 窗口长度比较

| 窗口 | 窗口数 | Macro-F1 | Balanced Accuracy |
|---:|---:|---:|---:|
| 250 ms | 74,695 | 0.377 | 0.412 |
| 500 ms | 35,376 | **0.412** | **0.450** |
| 1000 ms | 15,661 | 0.375 | 0.414 |

250 ms虽然样本更多，但单窗形状信息不够稳定；1000 ms包含更长上下文，但训练窗口数量减少且可能混入更多非平稳变化。500 ms在稳定性和样本数之间仍是当前最佳折中。

## 4. 结论

前两项优化均未超过当前500 ms size-specific CNN。后续测试继续固定500 ms，不将文件级attention MIL作为主结构。下一项为抓握建立阶段与稳定阶段双阶段输入。

## 5. 产物

- MIL：`artifacts/modeling/shape_cnn_file_mil/`
- 250 ms：`artifacts/modeling/shape_cnn_window_250ms_loso/`
- 1000 ms：`artifacts/modeling/shape_cnn_window_1000ms_loso/`
