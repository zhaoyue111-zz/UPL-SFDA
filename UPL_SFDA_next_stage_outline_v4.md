# UPL-SFDA 下一阶段执行纲要

## 总目标

利用 UPL 已有预测中的两个稳定信号：

- TP 通常具有更高的平均前景概率；
- FP 通常具有更高的预测方差。

当前全局 AUROC：

- 平均概率：0.7613
- 反向预测方差：0.7484
- 视觉原型差：0.6030，且部分病例方向反转

因此，下一步先验证“概率 + 方差”能否识别附着式 FP，再决定是否加入训练。暂不使用视觉原型，不直接删除边界体素。

---

## Stage 0：固定实验协议

保持原始 UPL-SFDA 不变，包括：

- 全局 entropy loss
- 数据增强
- 预测头
- 训练轮数
- 后处理
- 验证集和阈值

所有新增实验必须与同迭代、同 checkpoint 阶段的原始 UPL 比较。

记录：

```text
Dice
mIoU
Precision
Recall
FP volume
FN volume
Pred/GT volume ratio
Connected components
Largest component ratio
```

---

## Stage 1：离线构建联合可靠性信号

### 1.1 提取体素级信号

仅对 UPL 预测为前景的体素保存：

```text
mean_probability
prediction_variance
GT_label
case_id
```

定义：

```text
TP：prediction=1 且 GT=1
FP：prediction=1 且 GT=0
```

### 1.2 按病例标准化

分别在每个病例内计算：

```text
prob_score = zscore(logit(mean_probability))
var_score  = zscore(log(prediction_variance + eps))
```

不要跨病例直接标准化。

### 1.3 构建联合分数

```text
reliability = prob_score - lambda * var_score
```

依次测试：

```text
lambda = 0
lambda = 0.25
lambda = 0.5
lambda = 1.0
lambda = 2.0
```

分数越高，越像 TP；分数越低，越像 FP。

---
Stage 1-3：离线可靠性评估
python run_3d_upl_v4.py --config config/train3d_v4_offline_reliability.cfg --offline-reliability
输出目录：results_TMI_v4/v4_offline_reliability_lora_qkv_single_gpu_P0_liver/

## Stage 2：离线评价联合分数

每个 `lambda` 输出：

```text
Global voxel-level AUROC
Per-case AUROC mean ± std
Worst-case AUROC
Each-case AUROC
```

同时计算：

```text
TP 保留率 = 99% 时的 FP 删除率
TP 保留率 = 97% 时的 FP 删除率
TP 保留率 = 95% 时的 FP 删除率
```

### 通过条件

联合分数只有同时满足以下条件才进入训练：

1. Global AUROC 高于 0.7613；
2. 逐病例平均 AUROC 提高；
3. 最差病例不明显恶化；
4. 保留 99% TP 时能删除有意义比例的 FP；
5. 大多数病例中信号方向一致。

若联合分数不优于单独概率，则只保留平均概率。

---

## Stage 3：确定校准区域

不要对整个预测 mask 使用可靠性分数。

划分：

```text
core_fg：
稳定高置信核心，始终保留。

boundary_shell：
预测 mask 外侧边界壳层，仅在此校准。

interior_fg：
远离外边界的主体内部，保持原始 UPL 监督。
```

测试：

```text
shell width = 2 voxels
shell width = 3 voxels
shell width = 5 voxels
```

离线统计：

```text
壳层覆盖多少 FP
壳层包含多少 TP
壳层占整个预测 mask 的比例
```

选择能覆盖多数 FP、但不过多包含 TP 的最小宽度。

---

## Stage 4：连续软权重训练

保持原始 UPL 的：

```text
entropy loss
core 监督
主体内部监督
数据增强
```

只修改 `boundary_shell` 的伪标签监督权重。

### 权重形式

```text
normalized_reliability = sigmoid(a * reliability + b)

shell_weight =
w_min + (1 - w_min) * normalized_reliability
```

先测试：

```text
w_min = 0.7
```

有效后再测试：

```text
w_min = 0.5
```

### 监督规则

```text
core_fg：
原始硬前景监督，权重 1.0。

interior_fg：
保持原始 UPL 监督。

boundary_shell：
仍使用原始前景伪标签或 teacher 软标签，
但乘以 shell_weight。

reliable background：
保持原始 UPL 设置，不额外扩大背景区域。

entropy loss：
保持原始全局设置，不关闭、不屏蔽。
```

注意：可靠性分数只能降低可疑边界监督强度，不能直接把体素改成背景。

---

## Stage 5：渐进启用边界权重

```text
训练前 20%：
shell_weight = 1.0

训练中间 40%：
从 1.0 线性过渡到计算得到的 shell_weight

训练后 40%：
固定使用 shell_weight
```

若第一次验证 Recall 明显下降，立即停止并检查：

```text
shell 是否过宽
w_min 是否过低
标准化是否跨病例错误
联合分数方向是否写反
```

Stage 4-5：边界壳层软权重训练，w_min=0.7
python run_3d_upl_v4.py --config config/train3d_v4_boundary_w07.cfg
输出目录：results_TMI_v4/v4_boundary_reliability_w07_lora_qkv_single_gpu_P0_liver/
---

## Stage 6：训练通过条件

相比同迭代原始 UPL，必须满足：

```text
Dice 不下降
Recall 下降不超过 1 个百分点
Precision 提高
FP volume 下降
Pred/GT volume ratio 更接近 1
连通域数量不增加
最大连通域占比不下降
```

以下情况均判为无效：

```text
Precision 提高，但 Recall 明显下降
Recall 提高，但 Precision 下降
```

---

## Stage 7：视觉原型作为可选扩展

当前视觉原型差不稳定，暂不加入主门控。

先完成：

```text
前景原型只从高可靠核心构建
背景使用多个原型
逐病例归一化
检查病变病例中的方向反转
```

只有当原型信号满足：

```text
逐病例方向基本一致
AUROC 稳定高于 0.65
能够提升概率 + 方差联合分数
```

才加入：

```text
reliability =
prob_score
- lambda_var * var_score
+ lambda_proto * prototype_gap
```

---

## 执行顺序

```text
1. 离线组合概率和方差
2. 比较 AUROC
3. 比较固定 TP 保留率下的 FP 删除率
4. 确定最佳 lambda
5. 确定最小有效边界壳层
6. 仅在壳层加入连续软权重
7. 先训练 w_min=0.7
8. 通过后再测试 w_min=0.5
9. 通过后再考虑视觉原型
```

## 核心原则

> 先证明信号能区分 TP 和 FP，再把它作为边界软权重；禁止直接删除整片不确定边界。
