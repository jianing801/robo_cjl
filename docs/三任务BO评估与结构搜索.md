# 三任务 BO 评估与连续结构搜索

**「修复地形的BO」统一使用 `fixed_terrain_pcgrad` 微调。** 原机、初始 50 个结构和第 51～100 号候选都从同一第五轮 DAgger Actor 独立开始，取第 200 代策略评分。每任务 2048 个环境，Critic 不预热。三个任务均启用镜像增强与镜像损失，所有结构默认使用两项[微调加速](共享策略原生PPO微调说明.md#单结构微调加速)。三任务等权、价格权重 0.05、物理描述核及 200 Hz 确定性评估保持不变。

**从旧版切换时，用新目录重新微调并评估原机和前 50 个结构。** 即使旧版同样有 6144 个环境，只要原机或初始结构的负重任务未启用镜像，就不能沿用其微调结果、归一化分母或初始评分。可以继续使用结构清单、合规资产、专家检查点和第五轮共享 Actor。

[2026-12-05 的 100 结构结果](reference/bo_no_heading_equal_100_20261205/正式结果说明.md)和[旧原机归一化系数](reference/rpo_original_round5_ppo200/normalization.json)对应 4096 环境的历史协议。早期含扭矩的指标、五指标对照和 0.10 价格权重同样只供历史比较。

[总流程](跨形态多任务共享策略训练流程.md) · [共享蒸馏与选模](共享策略蒸馏详细说明.md) · [原机实测基准](原始配置基准.md)

<a name="第一步运行固定的-50-个结构并冻结尺度"></a>

## 双卡正式流程

主卡原机训练 1000 代，取同一次训练的第 200 代定标。第 1000 代和另外三个种子的两个检查点均单独评估，详见[原机基准](原始配置基准.md)。两卡均需使用相同的代码、共享策略、专家和绝对路径。

首次运行前，为 `RUN` 指定新的实验根目录。`SHARED_ROOT` 指向包含 `shared_policy_round5` 和 `shared_plan` 的共享策略根目录。主卡 `reference` 阶段优先核验并复用 `$RUN/original_assets/plan.json` 及配套资产。缺少该计划时，程序根据第五轮共享计划生成 SW-GP 预测的原机单结构计划。下面的命令用 `RPO_REFERENCE_PYTHON` 指定 HHTools 的 Python 解释器。在 `reference` 阶段也可省略 `--reference-python` 让程序自动查找。

在已加载运行环境的实例上，使用以下阶段入口。主卡先完成 `reference`，核验原机测量并将 `original_assets/`、`original_20261104/` 以及计划引用的资产按原路径同步给副卡，供 `last` 和 `repeat` 使用。两个分段分别使用原始第 21 组清单的第 1～30 和第 31～50 项。

```bash
flow=robolab/experiments/multitask_morphology/bo_dual_flow.py
common=(--root "$RUN" --shared-root "$SHARED_ROOT" --gpu 0)
# 主卡
python -u "$flow" "${common[@]}" --reference-python "$RPO_REFERENCE_PYTHON" reference
python -u "$flow" "${common[@]}" first
# 副卡，收到并验证主卡正式基准后执行
python -u "$flow" "${common[@]}" last && python -u "$flow" "${common[@]}" repeat
# 主卡，收到副卡第 31～50 项及分段完成记录后执行
python -u "$flow" "${common[@]}" --reference-python "$RPO_REFERENCE_PYTHON" search
```

阶段入口本身不负责跨主机传输。副卡可在分段完成后直接启动三个独立原机重复实验。主卡必须完成 50 项与 150 份测量的完整性检查，随后冻结评分并启动物理核搜索。各阶段均使用独立目录，重入时校验已有记录。新旧协议不得共用实验根目录。出现人工暂停标记时先确认暂停原因。

结果位于 `reports/original` 和 `reports/search`。汇总阶段可以用 `bo_dual_report.py --root "$RUN" --mode original` 或 `--mode search` 重新生成。失败结构保留在预算中，综合排名留空。

## 独立入口　测量原机和前 50 个结构

在仓库根目录执行。这里以迁移后的结构库为例。若使用从头生成的结构库，将 `experiment` 指向其根目录。

```bash
entry="$PWD/robolab/experiments/multitask_morphology"
experiment="$PWD/robolab/logs/multitask_full2500_physical_migrated"
continuation="$experiment/shared_policy_round5"
data="$experiment/bo"
panel="$data/calibration50_pcgrad_ppo200_fixed_terrain_6144_all_mirror_200hz"
reference="$data/original_rpo_reference_pcgrad_ppo200_fixed_terrain_6144_all_mirror_200hz"
scoring="$data/scoring_original_rpo_four_price_metrics_pcgrad_ppo200_fixed_terrain_6144_all_mirror"
search="$data/search_continuous_four_price_metrics_pcgrad_ppo200_fixed_terrain_6144_all_mirror_200hz"
```

### 原机

从已验证的原机单结构计划加载 SW-GP 预测模型、USD 和 AMP 参考动作。示例使用已保存的原机 `plan.json`，只读取结构和资产配置，策略仍从第五轮共享 Actor 重新开始。若该计划存放在其他位置，请改为对应路径。

```bash
conda run --no-capture-output -n robo_cjl python "$entry/bo.py" reference \
  --root "$experiment" --shared-continuation "$continuation" \
  --reference-plan /root/sj-tmp/rpo_native_conditions_all_fixed_std1000_20261127/plan.json \
  --output "$reference" --gpu 0
```

若迁移实例没有完整的蒸馏回放，可在首次 `reference` 命令附加 `--round5-reference` 并指定完整的旧原机前缀实测目录，仅用于核验第五轮起始策略及教师身份。后续 `initialize` 和 `search` 在这种情况下都加 `--round5-reference "$reference"`，指向新实测目录。旧原机评估不作为新分母。

待 `SCHEME_B_ORIGINAL_RPO_REFERENCE_READY` 出现，确认三项都成功。检查 `reference_protocol.json`、`candidate/tuning/manifest.json` 和 `candidate/bo_evaluation.json` 中的微调与测量身份。

### 前 50 个结构

```bash
conda run --no-capture-output -n robo_cjl python "$entry/bo_joint.py" initialize \
  --root "$experiment" --shared-continuation "$continuation" \
  --output "$panel" --measure-only --gpu 0
```

程序按原第 21 组固定顺序得到 50 个观测。这些结构与 200 个蒸馏选模结构无重叠。只有同一微调协议、同一第五轮起点及相同评估工况的 `measurements_completed.json` 通过校验后才能复用测量。同协议已完成的微调模型可以通过 `--reuse-finetuned-panel` 指定其目录，用于重新测量。

### 微调与固定工况

- 上楼、负重、跑步各 2048 个环境，共 6144 个。原机与所有候选都继承三个专家的 Critic 和固定动作标准差，PCGrad 更新共享 Actor。Rough 保留混合地形，按列固定地形等级分布。负重与 AMP 保持原有工况。
- 每代每环境采 24 步，执行 5 个 epoch，每个 epoch 分 4 个小批次。首代全部 20 次更新的学习率固定为 `1e-5`，第二代起按原生 KL 自适应调度。详见[微调配置和地形分配](共享策略原生PPO微调说明.md)。
- 微调后冻结 Actor，固定种子 `20261118`，每任务一条 20 秒试次（50 个结构共 150 条）。评估关闭观测噪声、推力、动力学和初态随机化及动作采样，50 Hz 控制、200 Hz 物理采样（步长 5 ms，每任务 4000 个物理步）。

**正式搜索的三任务并行评估**使用 `bo_joint.py`。每个候选完成 200 代后，在同一张卡上启动一次 Isaac Sim，为同一个冻结 Actor 建立上楼、负重、跑步三个独立场景。每个场景使用自己的资产、初态、指令和任务逻辑。三个场景共用物理时钟，每 5 ms 分任务采样一次。某个任务提前摔倒时，该任务只保存终止前的实际样本，其他任务继续各自的试次。

日志出现 `BO_JOINT_MEASURING` 表示已开始一次联合评估。三份报告和原始轨迹哈希通过校验后，程序写入 `candidate/joint_measurements/accepted.json` 并输出 `BO_JOINT_ACCEPTED`。此标记表示测量有效，任务成败以各自的评估报告为准。重启时继续使用同一个搜索目录。如果旧候选已逐项验收了部分串行测量，程序复用这些证据，补齐剩余任务。新候选的联合评估发生异常时保留错误并停止，处理后可用原命令续跑。

| 任务 | 20 秒工况 | 成功所需最小净行程 |
|---|---|---:|
| 上楼 | 从底部平地中央起步，距第一级 1 m，0.5 m/s；级高 7.5 cm，踏面深 30 cm | 2 m |
| 负重 | 平地直行，实装 10 kg，0.5 m/s | 2 m |
| AMP 跑步 | 平地直跑，1.5 m/s；使用与实际结构运动学匹配的参考动作 | 6 m |

固定工况沿世界水平 +X 方向计速度和净行程。楼梯覆盖至少两倍目标行程（默认 67 级），含起步段，不要求登顶。任务成功需要完整评估、没有摔倒或失败终止，且前向水平净行程达到指令行程的 20%。任一任务失败即为不可行观测，不生成综合代价、不参与最终可行排名；中断或场地越界等无效试次记录诊断原因，补跑直至有效。程序以原始评估和任务成功判据确定可行性，不以 Mean reward 或机械指标阈值代替。

<a name="第二步用原机基准冻结评分"></a>

## 第二步　用原机基准冻结评分

每个任务的原始报告在 `observed` 中保留绝对机械 CoT、速度 RMSE、横滚俯仰角速度 RMS、膝踝最大额定扭矩占比，以及正机械 CoT、机械功和全身关节原始轨迹。正式四指标只取前三项，并从结构键与冻结价格表计算第四项价格：

| 指标 | 定义（越低越好） | 原始字段 |
|---|---|---|
| 绝对机械 CoT | 全身各关节绝对机械功率之和积分，除以整机重量与水平净前进位移的乘积；负重含背包 | `absolute_mechanical_cot` |
| 速度 RMSE（m/s） | 世界水平 +X 实际速度与指令速度的均方根误差 | `forward_rmse_mps` |
| 横滚俯仰角速度 RMS（rad/s） | 横滚与俯仰角速度合成 RMS，衡量姿态波动 | `roll_pitch_rms_rad_s` |
| 六电机总价（元） | 两台膝电机单价之和＋四台踝电机单价之和，由冻结价格表和结构键计算 | `motor_total_price_cny`（评分时计算） |

原始报告的 `knee_ankle_max_rated_ratio` 仍为六个膝踝关节各自实际扭矩 RMS 除以持续额定扭矩的最大值，作为硬件负载诊断和五指标对照使用，**不参与当前四指标 BO 加权**。

正机械 CoT 单独保留；绝对机械 CoT 同时计入驱动和制动功，不能等同实际电耗。[TALOS 评估，式（10）](https://pmc.ncbi.nlm.nih.gov/articles/PMC8934419/)

### 默认四指标方案 `four`（本轮正式权重）

前三项运动指标以**该任务原机实测值为固定分母**，即 `z = 候选原始指标 / 原机对应原始指标`，不截断。第四项按冻结[电机价格表](电机候选价格记录.md)，计算 `z_price = (2 × 膝单价 + 4 × 踝单价) / 5900`；原机 10010L＋4340P 的六台电机共 5900 元。不计固定的其他电机或机械结构成本。原机四项分项均为 1。任务代价为四项按该任务权重线性加和，综合代价为 `(上楼 + 负重 + 跑步) / 3`，因此价格在综合代价中共占 0.05，原机综合代价为 1。

| 指标 | 上楼权重 | 负重权重 | 跑步权重 |
|---|---:|---:|---:|
| 绝对机械 CoT | 0.30 | 0.45 | 0.30 |
| 速度 RMSE | 0.20 | 0.30 | 0.45 |
| 横滚俯仰角速度 RMS | 0.45 | 0.20 | 0.20 |
| 六电机总价 | 0.05 | 0.05 | 0.05 |
| 合计 | 1.00 | 1.00 | 1.00 |

上表是当前正式等权搜索和七组灵敏度分析采用的任务内权重。上楼优先考虑机身平稳性，负重优先考虑运输成本，跑步优先考虑速度跟踪。权重是工程偏好，保留完整原始指标以便做敏感性分析。B 的九项运动分母由原机第200代真实测量确定，价格分母为三个任务共用的 5900 元；[既有 V4 分母](reference/rpo_original_configuration/normalization.json)仅为历史对照。固定参照和线性加权可参考 [OECD/JRC 综合指标构建手册](https://doi.org/10.1787/9789264043466-en)。

```bash
conda run --no-capture-output -n robo_cjl python "$entry/bo.py" freeze-scoring \
  --measurements-root "$panel" --original-rpo-reference "$reference" \
  --metric-profile four --output "$scoring"
```

默认权重从仓库的 `robolab/experiments/multitask_morphology/configs/bo_metric_weights_price005.json` 读取。后续确定新权重时，复制该 JSON、调整四项任务内权重（非负、每个任务和为 1），在上述命令追加 `--metric-weights <调整后的JSON路径>`，并指定新的 `--output`。正式等权三任务权重各为 1/3，可通过 `--task-weights` 指定七组独立偏好，价格表来自 `configs/bo_motor_prices_cny.json`，随评分一同冻结。

程序在 CPU 上核验原机、50 份原始测量的模型和协议身份，生成独立的 `scoring.json`（九项运动实测分母、三个任务共用的价格分母及冻结价格表、**本次冻结权重**和来源）、`initial_observations.json`（50 个重新计分的初始观测）和 `completed.json`。以后修改配置不影响已冻结的评分或历史实验；每套新权重必须单独建评分和搜索目录。旧测量、旧评分和旧搜索目录不改动。当前四指标评分身份为 `rpo_three_task_bo_scoring_v4` / `post_finetune_original_rpo_four_price_metrics`；旧含扭矩四指标（v2）只保留显式历史复算能力。

历史 0.10 价格权重下曾对原第 21 组固定顺序的 [50 个初始结构复算](reference/bo_initial50_price_four_20261201/initial_scores.json)：49 个三项任务均成功，48 个综合代价低于原机，最优为第 44 号（大腿 0.40 m、小腿 0.3166666667 m，膝 6248P、踝 6216P，六电机 4900 元），综合代价 0.7779604952390794。该归档为已有测量的重新计分，不是新训练；正式运行仍在数据根校验实际原始测量并冻结评分。

## 第三步　从前 50 个观测开始连续 BO

### 历史型号核/物理核对照与当前物理核搜索

两组从同一份 `initial_observations.json` 的 50 个观测出发，使用相同的 `scoring.json` 和 BO 种子 42。两组在相同的大小腿长度范围内连续优化，每轮均枚举全部 5 × 5 种膝踝组合，电机数量不限。两组各新增 50 个候选，每个候选独立微调 200 次，Critic 预热 0 次，再用固定种子 20261118 完成三任务评估。

| 组别 | 电机间相似性的定义 |
|---|---|
| 型号核 `categorical-price` | 膝、踝分别按型号是否相同计算 Hamming 核，相异型号之间使用同一关节的失配惩罚。 |
| 物理核 `physical-matern` | 膝、踝分别按总成质量、关节侧峰值扭矩、最高转速、关节侧等效惯量计算 Matérn-5/2 核。各特征按该关节五款电机的范围缩放至 0～1，再计算四维欧氏距离。 |

两组都用 Matérn-5/2 核比较大小腿长度，并分别拟合两个长度尺度。性能 GP 对成功结构拟合“实测总代价减去精确价格贡献”。选点时，在预测运动代价上加回该候选的价格贡献，对历史最低可行总代价计算期望改进，再乘以三任务均成功的预测概率。当前价格贡献为 `0.05 × (2 × 膝电机单价 + 4 × 踝电机单价) / 5900`，单价与权重取自冻结评分。未通过任务的候选占用一个名额，并为可行性模型提供失败标签。每次提议保存预测运动代价、精确价格贡献、预测总代价和成功概率。物理描述量用于比较离散选项的思路见 [Gryffin](https://arxiv.org/abs/2003.12127)。

正式等权实验采用物理核。若只跑正式组，执行以下公共设置和物理核命令即可。型号核只用于独立对照。两组应使用同一套本协议下冻结的评分、原机测量和共享 Actor，分别保存结果。[任务权重灵敏度分析](任务权重灵敏度分析.md)也使用物理核。

```bash
categorical="$data/search_continuous_four_price_metrics_categorical_price_pcgrad_ppo200_fixed_terrain_6144_all_mirror_200hz"
physical="$data/search_continuous_four_price_metrics_physical_matern_pcgrad_ppo200_fixed_terrain_6144_all_mirror_200hz"
common=(search --root "$experiment" --shared-continuation "$continuation"
        --scoring "$scoring/scoring.json"
        --seed 42 --trials 100 --updates 200 --no-critic-warmup-from 51 --no-ankle-quota --gpu 0)
```

型号核实例运行：

```bash
conda run --no-capture-output -n robo_cjl python "$entry/bo_joint.py" "${common[@]}" \
  --surrogate categorical-price --output "$categorical"
```

物理核实例运行：

```bash
conda run --no-capture-output -n robo_cjl python "$entry/bo_joint.py" "${common[@]}" \
  --surrogate physical-matern --output "$physical"
```

第一个新提议是 `BO_TRIAL 51 / 100`。每组各自更新 GP、提议和观测。故障恢复时在该实例重复本组原命令，指向相同目录和评分；人工暂停后在该命令末尾加 `--resume-paused`。两组通过 `manifest.json` 核验各自的代理身份。

将两个运行目录及其引用的测量资料放在同一分析环境可读的位置，设置 `categorical`、`physical` 和 `scoring` 后执行：

```bash
python "$entry/bo_compare_searches.py" --baseline "$categorical" --improved "$physical" \
  --scoring "$scoring/scoring.json" --output bo_paired_comparison.json
```

取两组都已完成的新增候选数作为共同预算。例如一组完成 17 个，另一组完成 15 个，两组都比较至第 65 个结构。比较同预算下各自的最低可行实测总代价，以及达到该预算前的失败次数；两组全部完成后比较第 100 个结构时的结果。保存多次快照时，每次指定新的输出文件名。

### 历史四指标搜索与 CPU 回放

旧型号核 `legacy` 直接拟合含价格的实测总代价。读取历史组时，将 `--baseline` 指向已校验的旧运行目录或归档根，省略 `--improved` 可单独查看历史结果。加入物理核结果时，应同时查看双方的价格处理、实际电机限制及预热差异。

已归档的 60767 旧四指标组共完成 100 个结构，新增 50 个全部成功，最低实测总代价为第 86 号的 0.7488818。该组设置过电机数量上限，实际 50 轮均保留了全部 25 种电机组合。第 51～55 号各做过 10 代 Critic 预热，第 56～100 号为零预热。与改良版比较时，第 51～55 号存在训练协议差异；这些观测也可能影响之后的选点。

**仅检验物理量的贡献。** 旧组直接学习含价格的总代价，可用来比较两套完整算法。在有限库 CPU 回放中，型号核和物理核均精确加回价格，每个种子从同一批结构起步，每步只揭示新选中的实测值。默认做 20 次配对回放，每次从 12 个已知结构出发，再选 8 个。输出目录须为新目录。`curves.csv` 记录每步最低代价，`replay.json` 记录首次找到库内最优的次数，以及到预算结束仍没找到的次数。

```bash
python "$entry/bo_replay_search.py" --panel "$scoring/initial_observations.json" \
  --scoring "$scoring/scoring.json" --output bo_cpu_replay
```

### 旧版直接学习总代价的型号核搜索（历史运行）

```bash
conda run --no-capture-output -n robo_cjl python "$entry/bo_joint.py" search \
  --root "$experiment" --shared-continuation "$continuation" \
  --scoring "$scoring/scoring.json" --output "$search" --trials 100 --gpu 0
```

也可通过根目录的统一入口启动同一流程（`--trials` 默认 100）：

```bash
conda run --no-capture-output -n robo_cjl python start.py bo --gpu 0 \
  --root "$experiment" --shared-continuation "$continuation" \
  --scoring "$scoring/scoring.json" --bo-output "$search"
```

不传 `--scoring` 时，搜索默认读取实验根目录下 `bo/scoring_original_rpo_four_price_metrics_pcgrad_ppo200_fixed_terrain_6144_all_mirror/scoring.json`。这个文件必须先冻结成功；其他四指标权重配置的评分目录显式传 `--scoring`。库外 AMP 参考动作使用独立 HHTools Python；默认自动定位，必要时传 `--reference-python <HHTools Python 路径>`。

- 前 50 个结构只加载冻结的原始观测和本次评分；首个新提议是 `BO_TRIAL 51 / 100`。新设计在大腿 0.20–0.40 m、小腿 0.25–0.45 m 的连续范围内搜索，默认五款膝电机和五款踝电机全部参与（25 种离散电机组合）。
- 约束 GP 对全部已完成的历史观测拟合，提议来自 Sobol 点与 L-BFGS-B 有界局部优化，最大化约束期望改进（EI × 可行概率）。改进阈值为所有已实测可行结构中的全局最优综合代价。不能把有限格点采样作为连续优化，也不因某款电机额外加罚。
- 采用旧版默认配额时，新增 50 个结构使用踝电机配额，五款踝电机均保留，膝电机不设此配额。前 50 个固定初始观测不计入配额，仅统计这轮已提议的新结构；同一提议因仿真故障重试仍只占一个名额。每次提议都使用同一个基于全部已完成观测拟合的 GP，配额仅限制可参与本次 cEI 最大化的踝电机，不改变综合代价、可行性定义、GP 训练数据或全局最优阈值。

| 正式搜索阶段 | 本轮新增结构数 | 踝电机提议条件（此前新增提议计数） |
|---|---:|---|
| 第 51–75 个结构 | 25 | 仅允许计数小于 5 的踝电机；结束时五款各评估 5 个 |
| 第 76–100 个结构 | 25 | 仅允许计数小于 15 的踝电机；按持续更新的 cEI 自由提议 |

因此，结束时每款踝电机在新增 50 个结构中出现 5–15 次，合计 50 次。配额保证各候选电机获得最低探索量，同时避免单一型号占据绝大多数搜索预算；它不是五个独立 BO 实验，也不是保证每款电机有相同最优性能的结论。

- 若新提议恰与旧库内的未评估结构完整物理键相同，才复用经核验的资产；库外结构按冻结 SW-GP 模型生成实际 URDF，并核验三个任务的物性与身份。按实际运动学重新生成和验证 AMP 八条参考动作，再进行原生 URDF → USD 转换。共享 Actor 保留原训练库物理归一化尺度。
- 新提议逐个保存确切腿长、电机、获取函数审计，随后完成微调和评估，再把真实观测加入 GP，直至总预算完成。预测代价不是实测结果。

如需显式限制允许名单，50＋50 搜索的15次上限要求至少四款踝电机（3×15不足50）。四款时前20次完成最低覆盖，后30次遵守上限。其他预算或导入已完成历史的续搜保留原规则。既有20上限的运行仅在已冻结提议没有超过15时续跑，保存独立 `ankle_quota_amendment.json` 记录生效位置及旧提议哈希，旧数据不改写：

```bash
--allowed-ankles DM-J4340P-2EC DM-J4340P-2EC-V1.1-48V DM-J6216P-2EC RS06
```

此参数只限制新增提议，不删除已测的 RS06/8009P 观测，也不修改评分。对在同一评分和协议下已完成的搜索，使用 `--history <已完成搜索目录>` 和新的独立 `--output`，若历史目录包含多个完成预算，应以 `--history-budget <编号>` 明确选择；总 `--trials` 设为希望达到的完整预算。调整四指标任务内权重或指标定义时使用新的评分文件，并从前 50 个 B 观测开始独立搜索。旧含扭矩四指标历史评分仅能显式用于 `bo.py score` 复算，不能作为当前 BO 的评分文件。

## 暂停恢复与保存产物

普通故障后重复原命令，沿用相同预算、算法、评分、配额、允许电机名单、输入身份和输出目录。人工暂停后明确加 `--resume-paused`。候选原生 PPO 每代记录奖励、Mean reward 和 PPO 诊断；仅在第 0 代、每 10 代、指定里程碑以及最终代写入完整学习状态，保留初始、指定里程碑和最近两份完整状态。该保存间隔不改变正常不中断的策略更新、采样或评价协议。候选从最近完整提交恢复 Actor、Critic、归一化器、固定的三任务动作标准差、两个 Adam、判别器、判别器归一化与采样缓冲区、实际学习率和随机数状态。故障或暂停后，如已有随后至多 9 代仅记录指标的更新，将保留旧尝试记录并从完整断点重新执行这些代数；尚未完成的更新也需重做。正式奖励 CSV 将按实际恢复后训练记录接续，避免重复代数。旧版检查点仅用于历史研究，不能接入当前微调。PhysX 场景及回合状态不恢复，重启仿真仍使用相同的随机回合计时方式。若初始化中断且尚未保存第 0 代，重新加载第五轮 Actor 和教师状态。训练结束但测量未完成时仅补测；原始历史和已提交数据不可修改。

| 产物 | 用途 |
|---|---|
| `proposal.json`、`observation.json` | 候选参数、获取函数记录、原始报告索引、分项与综合代价、可行性 |
| `candidate/tuning/checkpoints/`、`training_completed.json` | 每 10 代及初始、里程碑、最终代保存完整学习状态；保留初始、指定里程碑和最近两份完整状态。最终提交绑定 Actor 校验身份，各代均保留轻量指标记录 |
| `candidate/tuning/mean_reward.csv`、`training_reward.csv`、`candidate/training_timing.json` | 总体与分任务 Mean reward；按各任务自己的尺度看趋势，结合回合和终止计数。Mean reward 用最近结束的最多 100 个回合，重启接续已保存的窗口；训练计时累计实际子进程运行阶段，不计等待 |
| `candidate/bo_evaluation.json`、原始 200 Hz 采样及 `native_asset_evidence.json`（库外） | 三任务固定工况实测、原始物理量、模型与 USD 身份 |
| `budget_*.json` | 完成预算汇总、可行性和最优设计 |

## 单独微调、评价与复算

已有库内结构可通过共同 `shared_bank` 查询 `key`（大腿米、小腿米、膝踝完整型号）与任务 `design_ids`，再使用对应真实结构 ID：

```bash
conda run --no-capture-output -n robo_cjl python "$entry/bo.py" evaluate \
  --root "$experiment" --shared-continuation "$continuation" --gpu 0 --candidate 真实结构ID
conda run --no-capture-output -n robo_cjl python "$entry/bo.py" score \
  <评估目录>/bo_evaluation.json --scoring "$scoring/scoring.json"
```

统一入口也可直接微调库内候选，内部映射共同结构身份并调用同一个 BO `evaluate`。在已设置上文变量的终端执行：

```bash
conda run --no-capture-output -n robo_cjl python start.py 微调 \
  --root "$experiment" --shared-continuation "$continuation" \
  --candidate-task stairs --candidate-design-id 真实结构ID --gpu 0
```

`--candidate-task` 可选 `stairs`、`backpack` 和 `run`，用于在相应任务库中查询结构 ID。默认采用上述 6144 环境微调与三项固定工况评估，输出 `bo_evaluation.json`。通过 `--finetune-output` 指定单候选输出目录。人工暂停后用相同命令加 `--resume-paused` 恢复。已有同一候选、起始模型、训练预算和配置的完整微调可用 `bo.py evaluate --finetuned` 复用。

硬件性能 GP 实现也用于独立 [Rough BO](../rough_bo/粗糙地形优化说明.md)；其旧单任务教师和评价协议不等于三任务正式 BO。

旧版实机或原始测量导入的接口、格式和核验约定可在 Git 历史中的本说明查阅。历史评分数据与冻结代码保留其原始身份；新版四指标运行不得把 50 Hz 旧报告作为 200 Hz 实测报告。

## 两台独立 GPU 的固定50结构分段计算

两个实例必须使用同一冻结共享计划、第五轮 Actor 和原机 PPO200 基准。分段只影响初始结构索引，不改变每个结构的微调、固定评估或后续 cEI 算法。使用相同绝对实验路径（数据盘上的兼容链接保持已冻结路径可解析），不同实例上的磁盘相互独立：

- 原卡：原 `initialize` 命令增加 `--first-index 1 --last-index 27`。
- 新卡：同一命令增加 `--first-index 28 --last-index 50`。
- 每段完成写入 `shard_01_27_completed.json` 或 `shard_28_50_completed.json`；已有通过校验的报告直接复用，不重复 PPO 或评估。
- 新卡完成后按原路径同步 `design_28` 至 `design_50` 和对应分段完成记录。保留文件哈希和原始轨迹，不覆盖原卡第1–27号。
- 原卡使用同一 `initialize` 命令、去掉范围参数并加 `--finalize-only`。这一步不执行仿真，只验证两段身份、索引、报告、检查点及原始轨迹。完整覆盖50个结构后才写 `measurements_completed.json`，然后按原流程冻结评分、在原卡顺序搜索第51–100号。

禁止同一结构同时由两卡执行；人工暂停后仅在明确恢复时追加 `--resume-paused`。不同微调协议或不完整的分段不能合并。

## 五指标电机价格对照实验（独立于四指标）

在 `bo_joint.py search` 中省略 `--output` 时，程序读取 `scoring.json` 的方法标识，为新版四指标和五指标分别选择搜索目录。显式提供 `--output` 时使用指定位置。早期版本可能把五指标结果写在四指标默认目录名下；续跑时按清单里的评分哈希识别历史五指标实验，不能仅看目录名判断用了哪套权重。

沿用已有50个结构的200代模型与200 Hz原始评估，不重复训练定标结构。以用户确认的《电机候选价格记录》为准，只计算两台膝电机和四台踝电机：总价为 2×膝单价 + 4×踝单价。原机使用10010L和4340P，基准5900元，总价除以5900得到无量纲价格代价。固定分母、单价表、权重、原始评估和原机身份全部写入独立评分文件。没有通过三项任务的结构仍为不可行观测，不产生综合代价。

| 指标 | 上楼 | 负重 | AMP |
|---|---:|---:|---:|
| 绝对机械 CoT | 0.25 | 0.35 | 0.25 |
| 速度跟踪 RMSE | 0.25 | 0.25 | 0.35 |
| 横滚俯仰角速度 RMS | 0.35 | 0.20 | 0.15 |
| 膝踝额定扭矩利用率 | 0.10 | 0.15 | 0.20 |
| 六电机总价 | 0.05 | 0.05 | 0.05 |

三任务总权重仍为0.4/0.3/0.3。价格总权重因此为0.05；原机各任务和综合代价均为1。价格只参与 BO 评分，不进入 PPO 奖励或动作学习。此处为仓库五指标默认权重；已完成五指标对照若另有冻结权重（如价格及扭矩各 0.075 的实验），严格按其原冻结评分复现，不改动历史。新版四指标与五指标分别使用各自评分，价格的计算规则相同。

在同一个已完成50结构的面板目录上，用 `bo.py freeze-scoring --metric-profile five --measurements-root <面板> --original-rpo-reference <原机参考> --output <独立五指标评分目录>` 生成新评分，再用原有 `bo_joint.py search --scoring <五指标评分目录>/scoring.json --output <独立五指标搜索目录> --trials 100`（其余训练、结构库、GPU和参考动作参数与四指标正式入口相同）。不要把不同指标定义或权重的历史综合代价混合用于 BO；两套方案只需复用同一50个初始结构的原始测量并按各自评分生成代价。新增50个候选仍独立200代微调、单种子200 Hz评估。新配置位于 `configs/bo_metric_weights_five.json` 和 `configs/bo_motor_prices_cny.json`。两条实验可分别比较性能、价格和各自代价值；如需公平的交叉比较，使用同一评分口径对两条最终候选集合复算。
