# UPL-SFDA 渐进式改进计划（Codex执行版）

## 目标

在**不破坏现有连通性和召回率**的前提下，减少 UPL-SFDA 的附着式过分割。  
禁止一次性叠加全部模块；每一步必须先完成验证，只有有效才进入下一步。  
**无需重跑基线**，直接读取已有 UPL-SFDA 指标作为对照。

## 全局要求

1. 每一步单独建配置和日志，禁止覆盖上一阶段结果。
2. 固定数据划分、随机种子、训练轮数、后处理与评估脚本。
3. 每一步至少输出：
   - Dice、mIoU
   - Precision、Recall
   - FP volume、FN volume
   - HD95、ASSD
   - 连通域数量、最大连通域占比
   - prediction volume / GT volume
4. 任何阶段出现以下情况立即停止并回滚：
   - Dice 明显下降；
   - Recall 明显下降；
   - 连通域数量明显增加；
   - 过分割没有改善。
5. “有效”默认判据：
   - Precision 或 FP volume 明显改善；
   - Dice 不下降；
   - Recall 下降不超过 1 个百分点；
   - 连通性不变或更好。

---
baseline：
   实验        baseline iter1
   Dice        0.671880
   ΔDice       0
   mIoU        0.519127
   ΔmIoU       0
   Precision   0.778711
   ΔPrec       0
   Recall      0.611559
   ΔRecall     0
   FP volume   150223.5
   ΔFP         0
   Components  44.00
   ΔComp       0
   Pred/GT     0.784390

## Stage 1：全局 Entropy 诊断——已完成

定位 UPL-SFDA 中对整幅平均预测执行的 entropy minimization。
依次实验：
1. 完全关闭全局熵损失；
2. 仅在高置信区域计算熵损失；
3. 边界不确定区域不计算熵损失。
目的：验证全局熵最小化是否在强化“多个预测头一致地过分割”。

### 实验结果

- entropy_off：
  实验        stage1 entropy off
   Dice        0.687173
   ΔDice       +0.015293
   mIoU        0.535736
   ΔmIoU       +0.016609
   Precision   0.758967
   ΔPrec       -0.019745
   Recall      0.648988
   ΔRecall     +0.037428
   FP volume   178891.8
   ΔFP         +28668.3
   Components  37.50
   ΔComp       -6.50
   Pred/GT     0.855474
- entropy_confident：
  实验        stage1 entropy confident
   Dice        0.687208
   ΔDice       +0.015328
   mIoU        0.535782
   ΔmIoU       +0.016655
   Precision   0.759162
   ΔPrec       -0.019549
   Recall      0.648901
   ΔRecall     +0.037342
   FP volume   178642.9
   ΔFP         +28419.4
   Components  37.38
   ΔComp       -6.63
   Pred/GT     0.855133
- entropy_exclude_boundary：
  实验        stage1 entropy exclude boundary
   Dice        0.687196
   ΔDice       +0.015317
   mIoU        0.535764
   ΔmIoU       +0.016637
   Precision   0.758860
   ΔPrec       -0.019851
   Recall      0.649086
   ΔRecall     +0.037527
   FP volume   178996.0
   ΔFP         +28772.5
   Components  38.00
   ΔComp       -6.00
   Pred/GT     0.855702

### 结论

全局 entropy loss 同时维持真实前景召回和 mask 完整性。
高不确定边界中混合了真实前景与假阳性，不能通过统一关闭
或屏蔽 entropy 解决过分割。

后续恢复原始 UPL-SFDA 的全局 entropy loss，不再修改该项。
过分割应通过伪标签方向校准和边界壳层判别解决。

---

## Stage 2：保留全局 Entropy，区域化伪标签监督

保持原始UPL全 entropy loss 和权重不变。 根据多强度视图和多预测头划分：

- core_fg：稳定高置信前景； 使用硬前景伪标签
- envelope_fg：可能前景包络； 使用硬背景伪标签
- boundary_shell = envelope_fg - core_fg； 禁止使用硬前景伪标签
- reliable_bg：稳定背景。 保留原始entropy，并增加多视图一致性或软标签监督

目的： 判断 UPL 过分割是否主要来源于边界壳层上的错误硬伪标签， 而不是 entropy loss 本身。

进入下一阶段条件：

- FP volume 或 prediction/GT volume 明显下降；
- Dice 不低于已有 UPL；
- Recall 下降不超过 1 个百分点；
- 连通域数量不增加。

结论：
Stage 2 训练跑到 iter_000001 后验证
实验        stage2 core shell bg
   Dice        0.688908
   ΔDice       +0.017028
   mIoU        0.537561
   ΔmIoU       +0.018434
   Precision   0.750343
   ΔPrec       -0.028369
   Recall      0.658098
   ΔRecall     +0.046539
   FP volume   190632.3
   ΔFP         +40408.8
   Components  45.38
   ΔComp       +1.38
   Pred/GT     0.877365
没有抑制FP，反而进一步推动了前景扩张，而且连通域数量变多。这个版本不适合作为后续主分支。
---
修改为
Stage 2A：只改变壳层监督形式
恢复原始全局entropy； 恢复原始背景监督； boundary_shell从硬标签改为soft teacher标签； w_min分别测试0.3、0.5、0.7。

目标是找到Recall基本不降的设置。

实验结论：
w_min=0.3: Dice 0.686844, Recall 0.647671, Precision 0.759847, FP 177456.63, Components 36.38
w_min=0.5: Dice 0.686956, Recall 0.649495, Precision 0.757144, FP 180503.25, Components 36.88
w_min=0.7: Dice 0.686891, Recall 0.647755, Precision 0.759854, FP 177481.25, Components 35.88

teacher本身存在偏差，软标签只是在较弱地复制teacher，并没有真正区分困难真实前景和附着式假阳性。
效果变化非常小，说明w_min可能不是主要控制因素

Stage 2B：收紧可靠背景
在2A最优配置上：
reliable background只允许位于膨胀包络之外； 测试膨胀半径3、5个体素。 目标是避免稳定漏检区域被当作背景。
实验结论（基于w_min=0.5）：
dilation=3: Dice 0.687816, mIoU 0.536382, Recall 0.655137
dilation=5: Dice 0.688969, mIoU 0.537585, Recall 0.658968

Stage 2C：渐进式壳层降权
在2B最优配置上加入warm-up和线性调度。
只有满足以下条件才进入下一阶段：

Dice ≥ 0.696928；
Recall ≥ 0.865，最多下降约1个百分点；
Precision高于0.580089；
FP volume明显低于642928.75；
连通性不恶化

## Stage 3：分解图像、预测头和 Prompt 不确定性

### 修改

分别计算：

```text
U_image  = 不同强度视图间方差
U_head   = 不同预测头间方差
U_prompt = 不同文本 prompt 间方差
```

规则：

- 仅保留一个稳定 anchor prompt 参与主预测；
- 其他 prompt 只用于计算 `U_prompt`；
- 禁止多 prompt 等权平均。

增加验证统计：分别计算三种不确定性识别 FP、FN 的 AUROC。

### 目的

判断哪一种不确定性真正对应附着式假阳性。

### 进入下一步条件

至少一种分解不确定性对 FP 的识别优于原始总方差，并进一步改善 Stage 2 结果。

---

## Stage 4：单调边界门控

### 修改

仅对 `boundary_shell` 计算前景保留分数：

```text
keep_score =
sigmoid(
  bias
  - w1 * U_image
  - w2 * U_head
  - w3 * U_prompt
  - w4 * distance_to_core
)
```

所有 `w` 使用 `softplus` 参数化，保证非负，使不确定性和距离越大时保留概率单调下降。

规则：

- `core_fg` 永远保留；
- 只允许门控修正 `boundary_shell`；
- 禁止在 envelope 外新增前景。

### 目的

只收缩可疑外边界，不破坏主体区域。

### 进入下一步条件

Precision、FP volume、HD95 中至少两项改善，Dice 和 Recall 基本不降。

---

## Stage 5：目标域动态前景/多背景原型

### 修改

- 前景视觉原型：从 `core_fg` 特征均值获得；
- 前景语义原型：融合 anchor prompt 文本特征；
- 背景原型：从预测外部窄环区域聚类得到多个背景原型；
- 仅在 `boundary_shell` 比较前景与背景相似度。

```text
margin =
sim(feature, fg_proto)
- max_j sim(feature, bg_proto_j)
```

将 `margin` 加入 Stage 4 的 `keep_score`。

### 目的

利用目标域特征判断外扩边界更像目标还是邻近组织。

### 进入下一步条件

进一步降低 FP，同时不引入 ProtoContra 式欠分割。

---

## Stage 6：拓扑保持收缩

### 修改

对准备删除的边界体素执行简单点检查：

- 删除后主体仍保持单连通；
- 不允许删除连接两个主体区域的桥接体素；
- 不允许删除 `core_fg`；
- 只在 `boundary_shell` 内执行。

优先实现轻量级 3D simple-point / connected-component 检查，不先引入复杂 persistent homology。

### 目的

在提高 Precision 时保持 UPL-SFDA 已有连通优势。

### 成功标准

相比已有 UPL-SFDA：

- Dice 不下降；
- Precision 提升；
- FP volume 和 HD95 下降；
- Recall 基本保持；
- 连通域数量不增加；
- 最大连通域占比保持或提升。

---

## 可选 Stage 7：SAM 仅作为边界 Critic

仅当 Stage 1–6 已稳定有效后再做。

规则：

- box 由 `core_fg` 生成；
- SAM 只审核 `boundary_shell`；
- 不允许 SAM 修改 `core_fg`；
- 不允许 SAM 在 `envelope_fg` 外新增区域；
- 多次 box 扰动结果不一致时直接 ignore；
- SAM 结果只能作为边界可靠性分数，不能直接替换整幅伪标签。

---

## 执行纪律

Codex 每完成一个 Stage 后必须：

1. 保存代码 diff；
2. 保存配置、日志、指标和可视化；
3. 输出简短结论：是否满足进入下一阶段条件；
4. 未满足时停止，不得自动继续堆叠模块。
