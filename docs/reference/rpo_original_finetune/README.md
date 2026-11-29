# 原机三任务共享策略微调（固定三任务探索噪声）
 
## 实验身份

- 训练日期：2026-11-27；原始训练实例：4090D；迁入目标：5090（60767）。
- Git commit：bea148cd5a7901dec6757340990ab64d13814b00。
- 原机结构：tr_792ca9f47877；大腿 0.25 m，小腿 0.30 m；膝 DM-J10010L-2EC，踝 DM-J4340P-2EC。
- 初始化：第五轮 DAgger 共享 Actor，三个原生专家的 Critic、探索标准差以及 AMP 判别器初始化。
- 算法：单一共享 Actor，三个原生 Critic，PCGrad；三个任务的 23 维探索标准差分别固定为原生专家训练结束时的值；并非关闭观测噪声或训练随机化。
- 4096 个并行环境（楼梯 1366、负重 1365、AMP 1365）；每环境每代采样24步，PPO每代5 epoch、4 minibatch；Critic warmup 10代；1000代，每100代保存完整检查点。
- 全部使用原生专家训练工况；不修改三任务各自的奖励函数、原生观测及随机化。
- 本次为原机单结构验证，不用于推断所有形态的表现。

## 最终结果

训练耗时 7774 秒（2 小时 09 分 34 秒）。最终100代原始 Mean reward 均值：总体 30.7050，Rough 32.3891，负重 26.0544，AMP 33.5538。Rough 平均地形等级 1.5081 → 5.3946，最终141个环境达到等级9。

确定性正式评估，每任务20秒、同一随机种子20261118：

| 任务 | 工况 | 平均水平前向速度 | 水平前向行程 | 结果 |
|---|---|---:|---:|---|
| Rough | 0.5 m/s，楼梯高 0.075 m、宽 0.30 m | 0.5038 m/s | 10.0814 m | 成功、未摔倒 |
| 负重 | 10 kg，0.5 m/s | 0.4933 m/s | 9.8743 m | 成功、未摔倒 |
| AMP | 1.5 m/s | 1.4037 m/s | 28.0780 m | 成功、未摔倒 |

## 文件位置

所有原始记录在 /root/sj-tmp/rpo_native_conditions_all_fixed_std1000_20261127。

- tuning/shared_actor_finetuned.pt：最终共享 Actor（SHA256 d2675cfbb47749b4ade8083a664adf30009a7d0a7450aa8d44dbcc549ddeea4d）。
- tuning/checkpoints/：从0代到1000代每100代的完整训练状态及对应身份记录。
- tuning/mean_reward.csv：1000代总回报、三个任务回报原始数据。
- tuning/training_reward.csv：更完整的原始逐代训练指标。
- tuning/terrain_curriculum.csv：1000代地形课程统计。
- tuning/manifest.json、tuning/plan.json、tuning/training_completed.json：冻结训练参数、结构身份、模型校验凭证。
- evaluation/：三项正式评估的完整原始证据；comparison.json：评估及三种训练方案的对照汇总。
- mean_reward_comparison.png、rough_terrain_curriculum.png：原始曲线。
- launch.sh、evaluate_and_compare.py：原始启动及评估程序。已完成的实验无需再次启动。
- /root/sj-tmp/robo_shared_all_fixed_std_bea148c：原实验实际使用的冻结代码。
- /root/sj-tmp/shared-native-teacher-runtime-20261127：原生专家冻结运行代码。
- /root/sj-tmp/rpo_native_conditions_B1000_20261127/tuning/mean_reward.csv：旧对照组的522代原始奖励记录；这里只迁入这份对照记录，不代表该目录是完整的旧实验。

迁移保留原始路径和文件内容；原机参考资产、第五轮初始Actor、三位专家最终权重由5090实例已有的相同数据提供，不重复迁入整座结构库。没有启动训练或覆盖5090的已有实验。


## Git 归档与原始数据位置

本目录仅包含最新1000代原机实验的逐代原始奖励、地形数据、最终评估逐任务记录、完成凭证、文件校验清单与最新曲线（mean_reward.svg、rough_terrain_curriculum.png）。evaluation.json 保留实际三项试验及原始证据路径和哈希，删除了旧方案对照汇总字段。

5090 数据盘保留所有完整检查点、最终 Actor、原生轨迹数组、冻结运行代码和正式评估的原文件；仓库不重复存放大模型与轨迹数组。正式 BO 的200代原机实测分母仍单独归档，不使用1000代模型计算评分。

