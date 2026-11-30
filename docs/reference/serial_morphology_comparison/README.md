# 时间域单遍逐形态专家对照归档

三个对照实验均已完成各自规定的 PPO 更新和 2500 个结构的单次轮换。该归档与时空混合轮换的主方法独立；训练完成不等于步态性能或失稳率已经验证。

| 任务 | 结构数 | 并行环境 | PPO 更新 | 累计任务运行时间 | 服务器归档目录 |
|---|---:|---:|---:|---|---|
| Rough（上楼） | 2500 | 4096 | 12000 | 60:36:34 | `serial_rough` |
| 负重 | 2500 | 4096 | 12000 | 81:03:12 | `serial_backpack/cloud_completed_20261130` |
| AMP（跑步） | 2500 | 4096 | 5000 | 64:35:54 | `serial_amp/cloud_completed_20261129` |

服务器公共目录：`/data/chenjiale/robo_cjl/robolab/logs/multitask_full2500_physical_migrated/experts`。

## 模型与原始指标

- Rough：[训练数据](rough/raw_training.csv)、[身份摘要](rough/summary.json)、[导入校验](rough/server_import_validation.json)。最终模型 `model_11999.pt`，SHA256 `fcca6bea6adb08ced3312c739937809fbed16186cdedffe71691447790041a5f`。
- 负重：[训练数据](backpack/raw_training.csv)、[Mean reward 原始曲线](backpack/mean_reward.png)、[身份摘要](backpack/summary.json)、[模型索引](backpack/checkpoint_index.csv)、[遗忘对照的100个结构](backpack/retention_panel_100.csv)、[导入校验](backpack/server_import_validation.json)。最终模型 `model_11999.pt`，SHA256 `3b4045ee7a65722e2961f70677d7f459fa072b27c110db533a779b971bf82a7f`。
- AMP：[训练数据](amp/raw_training.csv)、[Mean reward 原始曲线](amp/mean_reward.png)、[身份摘要](amp/summary.json)、[导入校验](amp/server_import_validation.json)。最终模型 `model_4999.pt`，SHA256 `86169569b34b954a561ee7fc104a9761b2452f85efcd78f86aeb6bb5763683d6`。

负重实验从学校服务器的第5350代已提交断点继续，在租卡完成后6650代；完整原始日志、冻结源码、所有2500个阶段的身份及哈希随服务器归档保存。最终策略、优化器和训练配置未重置。负重保留与 Rough 一致的每1000代定期保存点及100种代表形态完成时的模型；两个任务的100个形态及轮换序号完全相同。AMP现有归档保留最终模型。学校历史目录与租卡原始数据均不删除。

累计时长包含运行期间的初始化、场景加载和失败启动开销，不累计离线等待。如果某代没有记录结束回合的 Mean reward，CSV 中保留原始空值，不插值或调整数值。由于逐形态切换与回合长度改变，训练奖励不能替代统一工况下的成功率、跟踪表现或遗忘评估。

模型文件不放入 Git；服务器归档才是模型、原始日志、TensorBoard、冻结源码及资产绑定的权威记录。
