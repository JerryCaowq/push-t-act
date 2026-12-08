# Push-T ACT policy experiments

最新版本：[ACT A — 700 条专家示范，50 场闭环测试成功 32 场（64%）](research/act-a64-20261208/README.md)。

- 数据：500 条圆周初始专家示范 + 200 条专家恢复示范，另有 50 条独立验证示范。
- 训练：基础训练100轮；继承第34,400个优化步权重后继续训练2,000步。不是总计2,100步。
- 测试：预先固定的新50场，32/50成功，平均最终IoU 0.764648。
- [逐回合结果](research/act-a64-20261208/experiment/fresh50_results.csv) · [数据泄露审计](research/act-a64-20261208/experiment/data_integrity_audit.json) · [采集、训练与推理代码](research/act-a64-20261208/code)
- [模型权重](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/policy_A_2000.pt) · [代码与报告 ZIP](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/act_A64_code_and_reports.zip) · [全部50场视频](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/A_fresh50_videos.zip) · [校验值](https://github.com/JerryCaowq/push-t-act/releases/download/act-a64-20261208/SHA256SUMS)。原始大规模图像训练数据未上传；二进制文件通过 [Release](https://github.com/JerryCaowq/push-t-act/releases/tag/act-a64-20261208) 分发。
- 这50场用于父模型/A/B对照，A在看到结果后被选为发布版本；64%不是选定A之后的额外独立复测成绩。未发现已检查记录中的训练/验证/测试数据混用。

此前764条版本的文件继续保留，说明如下。

---

# ACT 764条示范版本

本包对应补充100条停止示范之前的模型。训练包含原500条、已有14条恢复示范、新增100条恢复和150条停滞重启示范，验证集为独立50条。最佳权重来自第73轮，验证L1为0.354533。

模型输入为两路224×224 RGB和10维本体状态，第6关节使用sin/cos。模型预测50步7维OSC增量动作，评估时每次执行10步，潜变量取零。

正常开局的10个独立场景成功1场，平均最终IoU为0.269376，平均峰值IoU为0.516950。同起点停滞接管为0/10。逐场记录和配置位于experiment目录。

## 环境

在Linux环境安装requirements.txt及requirements-act.txt。原实验的直接依赖版本位于experiment/environment_versions.json。CUDA推理和EGL渲染需要可用NVIDIA驱动。

    python -m pip install -r requirements.txt -r requirements-act.txt
    python check_setup.py
    python train_act.py --help
    python evaluate_act.py --help

## 推理评估

将与experiment/provenance.json中SHA256一致的权重文件放入checkpoints/best.pt，然后运行下列命令。

    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python evaluate_act.py --checkpoint checkpoints/best.pt --cases-file experiment/evaluation_cases.csv --output evaluation_run --device cuda --exec-steps 10 --max-steps 2000 --video-count 2

## 训练

准备带成功验收的双相机HDF5轨迹，统一使用sincos_joint6表示。experiment/split.json记录原训练和验证的episode标识，experiment/checkpoint/config.json保留训练超参数和训练集归一化统计。

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python train_act.py --data DATA_DIRECTORY --split-file experiment/split.json --val-count 50 --output training_run --epochs 100 --batch-size 32 --samples-per-episode 16 --chunk 50 --hidden 256 --latent 32 --layers 3 --lr 0.0001 --kl-weight 10 --workers 0 --device cuda

数据目录和权重是运行所需的外部输入。采集、数据转换和合并流程可查阅collect_full_restart.py与run_full_restart_training.py。

## 版本追溯

源仓库分支和下载时提交见experiment/provenance.json。此目录来自服务器实验工作区，源文件指纹见SOURCE_SHA256.json。模型结构、训练器及评估器均与该权重兼容。

## 下载代码包

[下载已验收的代码 ZIP](act764_pre_stop_20261202.zip)

ZIP 的 SHA256 记录在 SHA256SUMS 中。
