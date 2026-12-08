# ACT A — 700 demonstrations, 64% closed-loop simulation success

本版本在预先固定的 50 个新仿真场景中成功 **32/50（64%）**。平均最终 IoU 为 **0.764648**，平均峰值 IoU 为 **0.818858**。这是 ACT 策略闭环成绩，非专家采集成功率。

## 训练数据

- **700 条训练示范：500 条圆周起始专家示范 + 200 条专家恢复示范**；另有 50 条独立验证示范。
- 训练集 406,692 个动作；验证集 33,725 个动作。每条轨迹 T 个动作对应 T+1 个观测。
- 目标位置与旋转固定；初始 T 位于半径 0.10 m 的圆周，theta 与 phi 覆盖 [-pi,pi)。桌面没有彩色干扰物。
- 新版专家使用打开的夹爪推动；抬手和夹爪实际到位即继续，避免重复固定等待。恢复轨迹仅以专家接管后的动作作为监督，失败策略前缀不参与动作训练。
- A 组没有使用后来为 B 组补采的 150 条示范。原始 RGB/HDF5 数据体积较大，未纳入本代码仓库；这里提供逐条数据清单、划分和采集代码。完整复现训练仍需要原始数据及相应恢复前缀。

## 网络与训练

输入为两路 224×224 RGB（birdview、agentview）和 10 维机器人自身状态；第 6 关节用 sin(q6)、cos(q6) 表示。共享 ResNet18 从头训练，没有使用 ImageNet 预训练权重。ACT 风格 CVAE/Transformer：hidden=256、latent=32、heads=8、layers=3、chunk=50；每个预测块输出 50×7 个 OSC 增量动作，并附带当前观测的 IoU 辅助预测。IoU 不是未来 50 步的真实状态输入。

损失为动作 L1 + 10×KL + 1×当前 IoU MSE。batch=32、训练随机种子42、AdamW、weight decay=1e-4、梯度裁剪1。每100个优化器更新步在独立验证数据上评估。

**训练步数不是 2,100 步。** 基础训练从头运行100轮（35,000个优化器更新），按验证集指标选择第99轮、第34,400步的权重。A 从该权重重新初始化 AdamW，以 lr=1e-5 继续训练 **2,000 个优化器更新**。因此本权重谱系经历 **34,400+2,000=36,400 步**；整项基础训练及 A 续训共执行37,000步，其中基础训练最后600步未被本权重继承。基础学习率为1e-4。

推理时 latent z=0，每次预测50步、执行10步后重新观测，控制频率20Hz，不使用时序集成。IoU 辅助头不参与动作选择或停止控制。

## 模型权重

- 文件：`policy_A_2000.pt`，85,877,323 字节。
- SHA256：`7ad83f614285270e7ae9d0785b65b1d6a60f3d3ab6f7c4aab18897e0fd4b7a3e`。
- 父权重 SHA256：`96397e5f2b8ac1d7f3596cf2fe8246ea822a7241ddfeea1f505ad1874c41b9c0`。
- 仓库中的 `experiment/model_config.json` 保存实际网络配置和训练集归一化统计。已通过 [act-a64-20261208 Release](https://github.com/JerryCaowq/push-t-act/releases/tag/act-a64-20261208) 分发，GitHub服务端SHA256和文件大小均与本地清单一致。

| 文件 | 下载 |
| --- | --- |
| A组权重 | [policy_A_2000.pt](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/policy_A_2000.pt) |
| 续训起点权重 | [parent_ready700_best.pt](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/parent_ready700_best.pt) |
| 代码、配置与报告 | [act_A64_code_and_reports.zip](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/act_A64_code_and_reports.zip) |
| 全部50场视频及离线浏览页 | [A_fresh50_videos.zip](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/A_fresh50_videos.zip) |
| SHA256校验值 | [SHA256SUMS](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/SHA256SUMS) |

视频包解压后打开 `index.html`。代码报告包对应源快照提交 c50fa77ce24aba25b818f8bb6668ee772aa41ee0；后续仓库文档添加了本下载链接。服务端上传检查记录见 [upload_verification.json](experiment/upload_verification.json)。

## 50 回合闭环测试

场景 seed 为82120000至82120049；逐回合结果见 [CSV](experiment/fresh50_results.csv)。每回合最多2,000个控制步。成功采用既定定义：真实 IoU >0.85，夹爪实际最低几何点高于 T 的最高点至少1 cm，T保持直立且在桌面上，连续10个控制步达成。仿真真值用于外部成绩统计和终止回合，不输入策略网络。这不能证明策略能自主决定永久停止或长期保持。

50个场景在采集、续训之前已固定；A权重及候选列表在任何新50场评估前锁定。32次成功、18次失败均保留，没有筛除失败回合。但公开选择 A 是在比较父模型/A/B 的新50场结果之后作出的，因此64%是这组固定对照场景上的实测成绩，存在比较后选择模型的偏差，不应称为选定A之后又独立复测的成绩。目前仅有一次训练随机种子和仿真结果。

## 数据泄露检查

审计未发现训练、验证、测试数据混用，见 [审计报告](experiment/data_integrity_audit.json)。已检查：

1. 700训练/50验证轨迹ID、来源场景ID互斥；与新50测试场景均无交集。未发现跨划分重复轨迹数值载荷或测试初始物体位姿精确重复。
2. 从700条训练轨迹重算归一化统计，与权重统计逐项一致；未使用验证或测试统计。
3. 重放A全部2,000步采样并与保存的采样器随机状态完全吻合：64,000个样本覆盖700条训练轨迹；新增150条、验证和测试采样数量均为零。动作块不会越过轨迹边界。
4. 750条训练/验证的10维自身状态全部可仅由机器人关节和夹爪观测重建；检查了1,400个训练缓存相机帧。策略输入不包含物体真值位姿、真实IoU、专家未来动作或视频文字标注。
5. 验证代码使用 eval/inference mode，无反向传播和BN统计更新；推理使用z=0，没有CVAE专家动作输入。权重、训练状态及BN更新计数符合父权重+2,000步谱系。
6. 全部50场权重hash一致，逐步轨迹重新计算成功标记仍为32/50。审计保证范围是已保存记录及实现的一致性，不能证明不存在任何未记录事件。

## 运行

记录环境为 Python3.11、PyTorch2.7.0+cu128、torchvision0.22.0+cu128、MuJoCo3.3.0、robosuite1.5.2；完整直接依赖见 `code/requirements-recorded.txt`。原运行使用本地 vendored robosuite；移植至新的 robosuite 安装时应先核对几何、渲染及单回合结果，不能预先保证逐位一致。

```bash
cd research/act-a64-20261208/code
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python evaluate_A.py --checkpoint /absolute/path/policy_A_2000.pt --output /absolute/path/replays --indices 0 6 --video
```

不指定 `--indices` 将运行全部50场。需要CUDA GPU及EGL环境。入口复用原 `circle_rollout.rollout`；训练/采集脚本保留原始实验路径，作为实验溯源，迁移时需要更改路径或恢复相应数据目录。`audit_A64_data_integrity.py` 同样依赖原始实验目录及完整数据，不是仅凭发布包就能运行的数据自证。

来源：Lena-overlap/push_t_expert_planner 的 feature/unified-letter-expert 分支，归档提交1968ee04bb752ecd1953393a009627ee76ecd6fd，后续实验源码见本目录。这里保留历史实验，不覆盖之前764条示范版本。
