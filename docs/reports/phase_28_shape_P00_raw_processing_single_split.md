# Phase 28：P00原始数据处理与左右手独立CNN单次测试

## 结论

P00原始数据已独立完成清单审计、信号QC、滤波、周期分段、500 ms窗口生成以及左右手CNN训练。左手单次测试Accuracy为33.33%，右手为75.00%，合并文件级Accuracy为57.14%。两套模型的训练文件Accuracy均为100%，尤其左手存在明显的小样本过拟合。

本次每只手只执行一次约80%/20%的文件级划分，左手测试3个文件、右手测试4个文件，因此结果方差很大，不应当当作P00的稳定最终准确率。

## 原始数据与标签审计

- 原始位置：`Data/Bipolar/P00/`。
- HDF5文件：60个，左手30个、右手30个。
- 文件可读：60/60；无NaN、Inf、恒定通道或重复条件。
- Shape任务使用`SPH`抓握文件：36个；每只手18个，每个shape各6个尺寸。
- 文件时长：50.50–51.14 s，平均50.75 s。
- P00原本被标记为pilot，因此此前正式P01–P15训练与分段均未包含它。本实验使用独立manifest和独立产物目录，没有修改正式数据集。

## 通道恢复与信号QC

P00 HDF5中的`ChannelName`为空，因此常规QC将60个文件标记为warning。进一步检查原始采集XML发现逻辑通道顺序为`5, 7, 13, 15`，与P01及后续正式数据完全一致；正式数据对这四路的命名依次是`EDC, FCR, FDS, FCU`。本次只在逻辑通道号完全匹配时启用这一显式映射，没有修改原始HDF5。

除通道名缺失外，信号QC未发现阈值异常：

- 近设备量程比例最大值：0。
- 滤波后谐波噪声比例最大值：0.03375，低于0.10阈值。
- 每文件四通道hold/rest比中位数最小值：2.035，高于1.2阈值。
- 最大绝对原始幅值：110,701.54 µV，低于±250,000 µV设备范围。

## 分段结果

- 60个文件生成300个抓握周期。
- 59个文件pass，1个文件warning。
- 唯一warning为左手`cylinder_70_CYL`的一次`offset_not_detected`；该文件不属于本次只使用`SPH`抓握的shape训练集。
- Shape任务需要的36个文件、180个周期全部为pass。
- 稳定段时长中位数3.854 s，范围3.463–4.000 s。
- 最终生成2,501个500 ms、50%重叠窗口。

## 训练设置

- 左右手分别训练独立的size-embedding CNN，单模型62,219个参数。
- 80 epochs，AdamW，seed 20260829。
- 从每手18个文件构建平衡五折，本次仅执行第1折作为一次80%/20%测试。
- 左手15个文件训练、3个测试；右手14个训练、4个测试。
- 先按文件划分，再生成/选取窗口，同一文件窗口不会跨训练与测试。
- 通道归一化参数只从当前手的训练文件拟合。

## 测试结果

| 手 | 训练/测试文件 | 训练Accuracy | 测试Accuracy | 测试Macro-F1 | Balanced Accuracy | Accuracy差距 |
|:---:|:---:|---:|---:|---:|---:|---:|
| 左手 | 15/3 | 100.00% | 33.33% | 16.67% | 33.33% | 66.67 pp |
| 右手 | 14/4 | 100.00% | 75.00% | 77.78% | 83.33% | 25.00 pp |
| 合并 | 29/7 | 100.00% | **57.14%** | **55.56%** | **61.11%** | 42.86 pp |

左手把cuboid、cylinder、sphere三个测试文件全部预测为cylinder，只正确1个。右手4个文件中正确3个，仅将80 mm cuboid预测为sphere。合并类别Recall为cuboid 33.33%、cylinder 100.00%、sphere 50.00%。

## 结果解释

1. P00数据可以被现有流程读取和训练，未发现会阻止建模的文件损坏或信号QC问题。
2. 左手训练100%而测试33.33%，是明显的过拟合/泛化失败信号；右手也存在25个百分点训练—测试差距。
3. 单次测试只有7个文件，一个文件会改变总体Accuracy 14.29个百分点；左右手单独看波动更大。因此57.14%只能描述本次固定划分。
4. P00左右手差异可能同时来自真实手侧差异、采集时段差异和抽到的测试文件不同，不能用一次划分断言右手一定更容易。
5. 若要获得稳定P00结论，应执行完整五折，使36个文件各作为测试一次；若继续检查训练轮数影响，还应至少复跑三个随机种子。

## 产物

- P00实验清单：`artifacts/p00_processing/manifest_p00.csv`
- 信号QC：`artifacts/p00_processing/signal_qc/file_qc.csv`
- 分段结果：`artifacts/p00_processing/segmentation/segments.csv`
- 训练总结：`artifacts/modeling/shape_cnn_P00_hand_single_80_20/summary.json`
- 文件预测：`artifacts/modeling/shape_cnn_P00_hand_single_80_20/file_predictions.csv`
- 左手权重：`artifacts/modeling/shape_cnn_P00_hand_single_80_20/checkpoints/P00_L_fold_1.pt`
- 右手权重：`artifacts/modeling/shape_cnn_P00_hand_single_80_20/checkpoints/P00_R_fold_1.pt`
- 完整处理与训练代码：`src/semg_pipeline/prepare_participant_manifest.py`、`src/semg_pipeline/run_shape_within_participant_hand_cv.py`
