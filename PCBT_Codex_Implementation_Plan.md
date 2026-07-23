# PC-BT：Prompt-Conditioned Bidirectional Boundary Transport 在 UPL-SFDA/VoxTell 中的实现规范

## 0. Codex 的工作边界与最终交付要求

本任务的目标是在现有 `/data/zy/UPL-SFDA` 仓库中实现一个可配置、可关闭、向后兼容的 **Prompt-Conditioned Bidirectional Boundary Transport（PC-BT，提示条件双向边界输运）模块**。Codex 必须先完整阅读当前仓库中与 VoxTell、UPL 多解码器、滑窗推理、LoRA、伪标签生成、训练循环、配置解析、checkpoint 保存加载和指标输出相关的实现，重点检查 `run_3d_upl_v4.py` 及其实际调用文件，然后再确定最小侵入式修改位置。不要把本方案简化成新的边界损失、概率阈值、壳层权重或最大连通域后处理；PC-BT 的核心是显式预测当前分割表面在法线方向上的**有符号几何位移**，从而同时处理过分割和欠分割。

Codex 只能修改或新增代码、配置模板、说明文档和命令清单，不得执行完整的训练、测试、验证、安装依赖，但可以执行编译、语法检查、单元测试、数据遍历、checkpoint加载等确保程序正常训练和测试时不会报错的命令。Codex 最终只需要汇报修改了哪些文件、每个文件承担什么职责、有哪些尚未验证的风险，并将用户需要手动执行的命令写入一个新的 `PCBT_COMMANDS.md` 文件；终端回复中也只列出这些命令，不执行它们。

---

## 1. 研究动机与必须保留的问题定义

现有 UPL-SFDA 的多个解码器可以产生平均前景概率和头间方差。已有离线分析表明，真实前景通常具有更高的平均概率，假阳性通常具有更高的预测方差，但这些标量信号只能中等程度地区分 TP 与 FP，而且方差在不同病例上的作用并不一致。固定边界壳层还会同时包含大量 TP 和 FP，因此继续调节 `lambda`、shell 宽度、置信阈值或伪标签权重，容易退化为依赖当前数据集的经验规则，也只能通过统一收缩提高 Precision，无法同时处理欠分割病例。

PC-BT 必须将任务从“判断哪些体素应当少学一点”改写为“判断当前表面在局部应该向内移动、向外移动还是保持不动，并预测移动多少”。方法的状态变量应当是当前预测的隐式表面或 signed distance field，而不是固定厚度的二值壳层。模块必须允许负位移、正位移和近零位移，分别对应过分割收缩、欠分割扩张和正确边界保持。

本实现的第一目标是搭建**通用方法骨架和可诊断的数据流**，而不是立刻追求完整论文版本的所有理论组件。实现必须支持后续在不同器官、不同模态和不同目标域上复用，避免任何依赖 P0 肝脏体积、特定病例分布、目标测试集 GT、固定体素间距或当前 AUROC 结果的逻辑。

---

## 2. 总体架构与现有 UPL 的职责划分

现有 UPL 多解码器保持为初始化与不确定性提供者。对于输入体数据 \(x\)，UPL 产生各解码器前景概率 \(P_h(x)\)，平均概率为 \(\bar{P}(x)=\frac{1}{H}\sum_h P_h(x)\)，预测方差为 \(U(x)=\operatorname{Var}_h(P_h(x))\)，初始 mask 为 \(M_0=\mathbb{1}[\bar{P}(x)>\tau]\)。PC-BT 不应替换 UPL，不应改写原有多解码器结构，也不应破坏原有 checkpoint 的加载方式；它应作为可选模块接收 UPL 的概率、方差、VoxTell 中间视觉特征、输入图像、文本 prompt embedding 和空间信息，并输出边界位移场或更新后的隐式表面。

推荐的数据流为：`UPL 多解码器前向 -> 平均概率/方差 -> 初始 mask -> SDF 与表面法线 -> 法线射线采样 -> PCBT 网络预测位移分布 -> 位移场聚合 -> SDF/概率更新 -> 可选拓扑投影 -> 最终预测`。训练阶段应允许冻结原 UPL/VoxTell 主体，只优化 PC-BT；也应允许后续实验选择 PC-BT 与 LoRA 联合优化，但第一版默认不得联合更新，以便确认模块本身作用并避免确认偏差。

PC-BT 必须通过明确配置开关启用，例如 `pcbt_enabled=false` 时，训练、验证、测试和 checkpoint 行为必须与当前 baseline 完全一致。不得因为新增模块改变默认推理阈值、decoder 平均方式、gamma 增强、多卡放置、LoRA 注入范围、原有输出目录或现有指标计算。

---

## 3. 建议新增的代码组织

不要继续把所有实现堆入 `run_3d_upl_v4.py`。应在仓库现有风格允许的情况下新增独立模块目录，例如 `pcbt/` 或 `voxtell_sfda/pcbt/`，并至少划分以下职责。实际文件名可以根据仓库结构调整，但职责必须分离，避免一个文件同时负责几何、采样、网络、损失和训练。

建议新增 `geometry.py`，负责二值 mask 到 signed distance field 的转换、物理空间梯度、法线计算、边界点选择、边界点下采样、位移场散射和 SDF 更新。建议新增 `ray_sampler.py`，负责沿边界法线在 3D 特征图、概率图、方差图和图像上进行可微采样，并统一处理坐标归一化、特征分辨率差异和 spacing。建议新增 `model.py`，定义轻量 PCBT 网络，只接收已经构造的射线 token，不重复编码完整体数据。建议新增 `losses.py`，集中实现无监督几何目标，并明确每个 loss 的输入、方向和 stop-gradient 边界。建议新增 `topology.py`，提供可选、默认关闭的拓扑合法性投影接口，第一版可以先实现保守的结构检查或占位实现，但不能偷偷使用 GT 或固定 LCC 假设。建议新增 `integration.py` 或适配器类，将 UPL 输出、VoxTell 特征、文本 embedding 和 PCBT 连接起来。

如果仓库已有模块化目录，应优先复用现有命名和导入方式。不要制造第二套 VoxTell 模型包装器，不要复制完整 UPL 前向代码。PC-BT 应通过 hook、明确的特征返回接口或对当前前向函数做小范围扩展来获得中间特征。

---

## 4. Signed Distance Field 与物理空间几何

PC-BT 需要将初始 mask 转换为 signed distance field \(\phi_0\)，约定必须在全仓库一致，例如内部为负、外部为正、零水平集为边界。Codex 必须在代码注释和文档中明确这个符号约定，因为位移方向完全依赖它。SDF 距离应优先使用毫米而不是体素数量，并从 NIfTI/reader properties 中读取 spacing；如果训练 patch 中 spacing 信息当前未被 dataset 返回，应扩展样本字典传递 spacing，而不是假设各轴为 1 mm。

第一版不要求 SDF 构造本身可微，因为它来自 stop-gradient 的 UPL 初始预测；但从边界射线 token 到 PC-BT 位移预测以及从位移分布到训练损失的路径必须可微。禁止在训练的每个 iteration 中对超大体数据进行代价过高的全分辨率 CPU 距离变换。应设计缓存、patch 级局部 SDF、低分辨率 SDF 或在数据准备阶段离线生成初始几何状态的接口，同时保证缓存来自当前冻结 baseline 或 teacher，而不是 GT。

表面法线定义为 \(n_s=\nabla\phi(s)/(\|\nabla\phi(s)\|+\epsilon)\)。法线必须按物理 spacing 修正梯度尺度，否则各向异性数据上的方向会错误。法线只在有效表面点使用，梯度模长过小、位于 patch padding 边界或采样射线越界的点必须被标记为无效，不得产生 NaN。

---

## 5. 边界点选择与跨数据集自适应采样

不要使用固定 2、3、5 体素壳层作为 PC-BT 的基本区域。表面点应来自 SDF 的零水平集邻域或由 mask 与一次形态学边界提取得到，但后续操作以每个表面点的法线射线为单位。为了控制显存，训练时从有效表面点中采样固定上限数量，例如 `pcbt_max_boundary_points`，但采样策略不能依赖 GT。默认应在主结构表面与其他连通结构之间做面积或不确定性平衡，避免绝大部分 token 都来自大器官的平坦区域。

不确定性在 PC-BT 中不作为“删除体素”的依据，而用于控制采样密度、搜索范围或位移分布温度。为跨数据集稳定，优先使用单病例内部 rank/CDF 归一化或稳健分位数归一化，不使用从当前数据集分析得出的绝对方差阈值。代码应提供统一的 `normalize_uncertainty_per_volume` 或等价接口，并保证该归一化在训练与推理中一致。

边界搜索半径应以毫米配置，例如 `pcbt_search_radius_mm`，采样步长也以毫米配置，例如 `pcbt_ray_step_mm`。对于不同 spacing，应转换为连续归一化坐标后通过 `grid_sample` 或等价三线性插值采样，禁止把毫米值直接当作体素索引。为保证第一版可运行，可以采用对称固定最大半径并通过不确定性调节有效 mask，而不是为每个点创建不同长度 tensor。

---

## 6. 射线 token 的组成与特征对齐

每个边界点 \(s\) 沿法线位置 \(x_k=s+r_k n_s\) 构造射线 token。第一版至少包含以下信息：VoxTell 一个明确选定的中间视觉特征 \(F(x_k)\)、UPL 平均概率 \(\bar{P}(x_k)\)、UPL 方差或标准差 \(U(x_k)\)、归一化相对位置 \(r_k/R\)、法线方向局部强度变化或图像值、类别 prompt embedding 的投影。可选加入 SDF 值、不同解码器的完整概率向量、局部梯度模长和尺度编码，但不要一次性加入过多未经验证的通道。

视觉特征层不能硬编码成 P0 实验中效果最好的索引。应通过配置指定，默认复用 VoxTell 当前用于 prompt decoder 的 selected layer，或者允许多层投影后融合。所有特征必须在进入 PCBT 网络前投影到统一维度，并明确哪些分支冻结、哪些投影属于 PCBT 可训练参数。不要为了获得 token 而重复调用完整 encoder 多次；应扩展一次前向返回必要特征并复用。

文本 prompt embedding 必须参与 PCBT，而不是只在 UPL 初始预测中出现。推荐将类别文本 embedding 投影为条件向量，通过 FiLM、cross-attention、加性条件或 token 拼接影响射线编码。第一版应支持单 prompt，也应为多 prompt 保留维度；不能把 `liver` 写死在模块中。

图像强度只能作为辅助证据，不能假设 CT 肝脏具有固定 HU。使用当前 VoxTell 预处理后的归一化图像，并通过局部差分、梯度或射线内相对变化表达边缘，避免跨 MRI/CT 时依赖绝对强度范围。

---

## 7. PC-BT 网络输出定义

PC-BT 网络推荐采用轻量 1D Transformer encoder、双向 1D convolution 或小型 attention block，输入形状应清晰定义为 `[B, N_boundary, K_ray, C_token]` 或折叠后的等价形式。网络不应重新做完整 3D segmentation，而只对每条边界射线建模。实现时必须显式处理 padding mask、越界采样点和无效边界点。

首选输出是离散位移候选上的概率分布 \(\pi_s(k)\)，经过 masked softmax 后得到期望位移 \(\delta_s=\sum_k \pi_s(k)r_k\)。这种形式比直接回归位移更容易表达多峰不确定性，也能输出位移熵。应同时输出 `delta_mm`、`transport_confidence` 或 `transport_entropy`，以便后续诊断。位移符号必须通过单元注释明确：在选定 SDF 符号和外法线定义下，负值代表向内还是向外，必须由几何推导确定，不能凭直觉写死。

需要提供最大位移约束和零位移先验，避免初始化阶段边界大幅跳动。推荐将最后一层初始化为接近零位移分布，或者给中心候选位置较高初始偏置，使启用未训练 PCBT 时接近 identity。禁止随机初始化后直接改变 baseline 推理结果。

---

## 8. 位移场聚合与表面更新

边界点上的位移需要转换为稠密或窄带更新。实现应选择一种明确且数值稳定的方案：可以在表面点附近用核函数散射位移并更新 SDF，也可以构造窄带速度场后进行一次 level-set 风格更新。第一版不要求复杂 PDE 求解，但必须保证更新只发生在指定物理窄带内，远离表面的核心区域和背景保持不变。

建议定义窄带权重 \(w(x)=\exp(-|\phi_0(x)|/\sigma)\) 或紧支撑函数，将插值后的位移/速度作用于 \(\phi_0\)，得到 \(\phi_1\)。最终概率可以通过温度化 sigmoid 从 SDF 得到，也可以将更新后的 mask 与原 UPL 概率进行残差融合。无论采用哪种形式，都要保持最终输出可导，并且在 PCBT 关闭或位移为零时严格恢复 baseline。

第一版默认只进行一次 transport iteration；配置中预留 `pcbt_num_iterations`，后续可以共享权重迭代 2–3 次。不要一开始实现复杂循环和跨迭代 teacher 更新，避免难以定位问题。

---

## 9. 无监督训练目标的语义与几何闭环

PC-BT 仍然需要损失，但损失只用于学习一个明确的位移生成模块，不能重新退化为对最终 mask 的任意重加权。第一版建议实现以下三类核心目标，每一项必须有独立配置权重、独立日志和可单独关闭的开关。

### 9.1 跨增强位移等变一致性

对同一输入构造保持几何不变的强度增强视图，分别生成 UPL 证据和 PCBT 位移。因为增强不改变真实空间位置，配准到同一坐标后，两种视图的位移分布或期望位移应保持一致。应使用一个分支 stop-gradient 作为 teacher，避免两个分支共同塌缩。若未来加入空间变换，必须严格变换法线和位移方向，第一版不要加入旋转、弹性变形等复杂空间增强。

一致性作用对象应优先是位移分布、期望位移和 transport confidence，而不是仅对最终分割概率做 MSE。这样才能保持方法的几何主题。

### 9.2 提示条件的内外语义排序

对于预测边界位置及其法线内外采样点，真实器官边界应满足内侧比外侧更符合类别 prompt。构造语义分数 \(S_c(x)=\cos(W_fF(x),W_tT_c)\)，并在更新后的候选边界两侧使用 margin ranking 或 logistic ranking，使内侧语义高于外侧语义。排序距离必须使用毫米，且只在采样有效的射线上计算。

不要假定初始 mask 的内外永远正确；对于 transport confidence 很低或语义趋势不明确的射线，应降低排序损失，而不是强制收缩。可以通过 teacher 视图稳定性、射线内语义单调性或位移分布熵构造 stop-gradient 有效性权重，但第一版不要用 GT 或手工病例规则。

### 9.3 不确定性感知的最小输运正则

为了避免边界无约束移动，加入最小输运正则，惩罚绝对位移或位移二阶变化。确定区域应更倾向于零位移，高不确定区域允许更大搜索和修正，但不确定性不能直接决定方向。正则权重使用病例内归一化不确定性，避免固定阈值。

可以加入表面平滑项约束邻近边界点位移变化，但必须按物理距离建立邻域或在稠密速度场上计算，不要把随机采样点的索引顺序当作空间邻接。

---

## 10. 拓扑投影的实现边界

拓扑投影是可选增强，不应阻塞第一版 PCBT 主流程。新增统一接口，例如 `project_topology(initial_mask, updated_sdf, confidence, spacing, config)`。默认 `pcbt_topology_mode=none` 时完全不修改结果。后续模式可以支持保守的 simple-point 更新、低持久性小组件抑制或主结构保护，但不得无条件使用最大连通域，因为未来可能扩展多器官、双肾、多个病灶或天然多连通目标。

第一版如果无法可靠实现 3D 数字拓扑，可以只提供清晰的抽象接口、配置校验、日志和 `none` 实现，不要写一个名为 topology projection、实际只是 LCC 的伪实现。若实现小组件处理，应基于模型自身置信度和跨阈值持久性，不使用 GT，也不要在训练和测试之间使用不同隐藏规则。

---

## 11. 训练策略与参数冻结

第一版 PCBT 训练默认冻结 VoxTell backbone、prompt decoder、UPL 多 decoder 和现有 LoRA，只训练 PCBT 自身的投影层、射线编码器和位移头。需要新增明确的 optimizer 参数收集逻辑，打印 PCBT 参数量与总参数量，确保没有意外解冻原模型。后续配置可以允许 `pcbt_joint_lora=true`，但默认必须为 false。

UPL 产生初始概率、方差和特征时应使用冻结 teacher 路径并 stop-gradient，避免 PCBT 的无监督损失反向改变初始伪边界。完成 PCBT 独立消融后，才考虑联合适应。不要把已有 foreground/background Dice、entropy 和 PCBT loss 全部默认相加；第一版应提供两种明确模式：`pcbt_only` 用于训练边界模块，`upl_plus_pcbt` 作为后续联合模式，默认先实现并验证前者的数据流。

训练样本选择不得读取目标域 GT。当前仓库中如果仍有通过标签生成 foreground crop mask 的路径，PCBT 模式必须禁用或替换为 baseline/teacher 伪标签引导。最终测试病例 GT 不得参与 crop、停止条件、best checkpoint 选择、超参数选择或模块开关。若没有独立无监督停止准则，默认保存固定 epoch 的 final checkpoint，并在文档中说明 best-by-GT 仅可作为调试选项且默认关闭。

---

## 12. 推理策略与滑窗兼容

PC-BT 必须兼容当前 3D 滑窗推理。最优做法是先获得完整 crop 空间的 decoder 概率、方差和必要特征，再在完整 crop 空间构造 SDF 和边界输运，避免每个滑窗独立移动边界后在重叠区域产生不连续。如果完整中间特征显存过高，应设计特征缓存或分块射线采样，但最终边界几何必须在统一坐标系中处理。

训练 patch 和完整体推理之间的几何定义必须一致。若训练阶段只能在 patch 内运行，必须排除接近 patch 边缘且射线不完整的表面点，并记录有效边界点比例。推理时输出 baseline mask、PCBT 更新 mask、SDF、位移场、位移置信度和必要的 debug NIfTI，所有 debug 输出均通过配置开关控制，默认关闭以节省磁盘。

最终预测阈值不能根据当前测试集重新搜索。若更新结果由 SDF 零水平集确定，直接使用 \(\phi<0\)；若输出概率，则沿用统一固定阈值并在配置中明确。

---

## 13. 配置项设计

新增配置必须集中、命名一致并有默认值。建议至少包括：`pcbt_enabled`、`pcbt_train_mode`、`pcbt_feature_layer`、`pcbt_feature_dim`、`pcbt_hidden_dim`、`pcbt_num_layers`、`pcbt_num_heads`、`pcbt_search_radius_mm`、`pcbt_ray_step_mm`、`pcbt_max_boundary_points`、`pcbt_uncertainty_normalization`、`pcbt_num_iterations`、`pcbt_narrow_band_mm`、`pcbt_loss_equiv_weight`、`pcbt_loss_semantic_rank_weight`、`pcbt_loss_min_transport_weight`、`pcbt_loss_smooth_weight`、`pcbt_topology_mode`、`pcbt_joint_lora`、`pcbt_debug_outputs` 和 `pcbt_checkpoint_path`。

所有配置读取都应有类型转换、范围检查和清楚的错误信息。搜索半径必须大于零，步长必须大于零且不大于半径，ray 采样点数量应自动推导并保证包含零位置。禁止在代码中散落 P0 专用默认值。默认关闭 PCBT 时不应要求这些依赖或参数存在。

---

## 14. Checkpoint 与向后兼容

checkpoint 必须保存 PCBT 是否启用、PCBT 配置摘要、PCBT state dict 和原有 UPL/VoxTell state dict。加载时应先根据 checkpoint 元数据构建相同架构，再执行严格加载；不能使用 `strict=False` 隐藏结构不匹配。旧 baseline checkpoint 不包含 PCBT 参数时，应允许以 baseline 初始化并新建 PCBT；PCBT checkpoint 加载到未启用 PCBT 的运行中应给出明确提示，而不是静默忽略。

不要改变现有 LoRA attention QKV 的 key 命名与加载逻辑。PCBT 参数应放在独立命名空间，例如 `pcbt.*`，避免与 `base_model`、`decoder_heads` 或 LoRA 包装器冲突。

---

## 15. 日志、可解释性输出与防止错误实现的检查项

训练日志至少记录有效边界点数、平均搜索半径、平均绝对位移、正位移比例、负位移比例、近零位移比例、位移分布熵、越界射线比例、每项 PCBT loss、PCBT 梯度范数和更新后预测体积变化。只记录 Dice 或最终 loss 不足以判断模块是否真的学习了双向输运。

实现完成后应提供静态检查清单，但不要由 Codex 执行。清单必须要求用户手动确认：PCBT 关闭时输出与 baseline 完全一致；初始位移头为 identity；位移正负号与 SDF 约定一致；所有距离使用 spacing；射线 token 中真正包含 prompt 条件；方差只影响搜索或正则而不直接决定收缩；训练不使用 GT crop；测试 GT 不参与 checkpoint 选择；旧 checkpoint 可以严格加载；新增 checkpoint 能严格恢复；训练与推理使用同一几何定义。

---

## 16. 分阶段实现顺序

### Phase A：只实现几何与数据流

先实现 SDF、物理法线、边界点采样、射线采样、prompt 条件 token 和 debug 输出，不加入训练。新增一个可由用户手动调用的 dry-run/debug 模式，输出射线数量、有效率、特征维度和可视化文件，但 Codex 不得执行该模式。此阶段要确保对不同 spacing、不同体积尺寸和空 mask 有明确处理。

### Phase B：实现 identity 初始化的 PCBT 网络

实现射线编码器和位移分布头，初始输出接近零位移。将其接入完整体推理，但默认配置仍关闭；启用未训练模块时，更新 mask 应与 baseline 基本一致。不要在此阶段加入拓扑投影或联合 LoRA。

### Phase C：实现三类无监督目标与 PCBT-only 训练

加入跨增强位移一致性、提示条件内外排序和最小输运正则，只优化 PCBT。修复或绕过任何目标 GT 引导 crop 和 test-GT best checkpoint 逻辑。添加 final checkpoint 和手动运行命令。

### Phase D：实现诊断输出和离线评估接口

输出 baseline 与 PCBT 的体积变化、位移方向统计、连通组件变化和边界距离类指标接口。评估代码可以读取 GT 计算结果，但必须与训练逻辑完全隔离，并在命名上明确 `evaluation_only`。不得把评估获得的阈值反写进训练。

### Phase E：预留拓扑投影和联合适应接口

只在主流程稳定后实现。若无法保证正确数字拓扑，不要伪造完整实现；保留接口和 TODO 文档即可。

---

## 17. 明确禁止的错误实现

禁止将 PC-BT 实现为固定 shell 上的 BCE、Dice、entropy 或概率重加权。禁止只预测“收缩强度”而没有向外扩张能力。禁止用平均概率低于某阈值直接把体素改成背景。禁止让方差符号直接决定边界移动方向。禁止使用目标 GT 构建原型、选择边界点、选择 crop、调节搜索半径或保存最佳 checkpoint。禁止把最大连通域后处理包装成拓扑投影。禁止忽略 spacing。禁止训练时按完整病例标准化、推理时按 patch 标准化，或反过来。禁止重复调用 VoxTell encoder 获取同一批特征。禁止修改 baseline 默认行为。禁止用 `strict=False` 掩盖 checkpoint 问题。

---

## 18. 需要新增的文档和命令清单

新增 `PCBT_IMPLEMENTATION_NOTES.md`，说明最终采用的文件结构、关键张量形状、SDF 符号、位移符号、物理坐标换算、训练冻结策略、已知限制和后续拓扑扩展计划。新增 `PCBT_COMMANDS.md`，只包含用户手动执行的命令，至少覆盖：查看 diff、运行 PCBT 几何 debug、运行 PCBT-only 训练、从 checkpoint 测试、运行 evaluation-only 指标、关闭 PCBT 复现 baseline。命令中的配置路径和 checkpoint 路径如果无法从仓库确定，使用清晰占位符并解释替换位置。


---

## 19. 方法参考与差异化提醒

实现设计可以参考但不能照搬以下方向：signed distance field 和 level-set 风格的隐式表面表示；沿轮廓或法线进行边界 refinement 的方法；使用 1D ray/profile 建模局部边界证据的方法；不确定性引导的 test-time adaptation；数字拓扑中的 simple-point 更新；persistent homology 或跨阈值持久性用于小组件稳定性分析；SharpContour 等轮廓细化方法。正式论文中的创新点必须放在 source-free 医学 VLM 场景下的 prompt-conditioned、bidirectional normal transport、uncertainty-as-search 和 topology-valid update 的组合闭环，而不能只写成“新增一个 boundary refiner”。

参考只用于帮助理解设计空间。Codex 不要联网检索或复制外部仓库代码，不要新增未经必要性论证的依赖。如果现有 PyTorch、SciPy、SimpleITK 和 nnU-Net 工具足够，应优先使用已有依赖。

---

## 20. 最终验收标准

静态实现完成后，仓库应满足以下结构性条件：PCBT 通过配置完全可关闭；baseline 原路径不受影响；PCBT 模块能够获得平均概率、方差、视觉特征、prompt embedding 和 spacing；边界由 SDF/法线定义而不是固定壳层；输出支持正、负和零位移；位移使用毫米；PCBT 初始行为接近 identity；训练默认只更新 PCBT；无监督损失作用于位移或几何语义关系；训练不读取目标 GT；checkpoint 可区分 baseline 与 PCBT；日志能证明模块是否真的执行双向输运；所有需要执行的命令只写入文档，不由 Codex 运行。

完成修改后立即停止。不要执行训练、测试、安装、编译、语法检查或评估，只输出修改摘要、风险清单以及 `PCBT_COMMANDS.md` 中的命令。
