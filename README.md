# FastRender PCFlow 2

基于 Wan2.2 TI2V-5B 的代理视频到 RGB 视频训练代码。输入逐帧对齐的结构代理、RGB 首帧和文本，训练完整 DiT；VAE 与文本编码器保持冻结。代理类型支持 `graybox`、`semantic`、`depth` 和 `coarse_mesh`。

两阶段的全局 batch 都为 **32**。第一阶段使用原版 Large latent loss，第二阶段使用 **LCFM + Internal LCPL**。默认 K=1，验证与推理使用一步 Euler 更新。

| 配置 | 第一阶段 `short` | 第二阶段 `full` |
| --- | --- | --- |
| 原始视频数 | 9,600 | 20,997 |
| 训练片段 | 每条原视频分为 5 段，补齐到 33 帧 | 158 帧完整视频，补齐到 161 帧 |
| 分辨率 / 帧率 | 1344×768 / 24 FPS | 1344×768 / 24 FPS |
| GPU / 每卡 batch | 8 / 4 | 8 / 4 |
| 全局 batch / 梯度累积 | 32 / 1 | 32 / 1 |
| loss 前向分组 | 每卡逐条处理，4 次反向后更新一次 | 每卡逐条处理，4 次反向后更新一次 |
| 优化器步数 | 1,500 | 1,200 |
| 学习率 | 100 步线性预热至 2e-5，随后固定 | 固定 1e-5 |
| EMA | 0.995 | 0.995 |
| progress | 50% 取 p=0，其余均匀采样 [0,1) | 均匀采样 [0,0.95) |
| 训练目标 | `(1-p) × latent endpoint MSE` | `(1-p) × [LCFM + λ(p) × LCPL]` |

第二阶段 `LCFM = endpoint consistency MSE + 0.001 × velocity consistency MSE`，`λ(p)=max(0,p-0.5)`。Internal LCPL 比较 student 与 teacher 在冻结 Wan decoder 五层上的归一化特征，原始层权重为 `[1, 0.5, 0.25, 0.125, 1]`，计算前归一化。它不使用外部 LPIPS、DISTS 或图像梯度损失，也不使用梯度对齐。方程、取层与视频时间窗口适配见 [loss 说明](docs/pcflow_losses.md)。

## 显存与参数更新

默认两阶段使用 BF16 执行 DiT 前向及 block checkpoint 重算。主参数、FSDP 梯度归约、损失统计、AdamW 和 EMA 使用 FP32，TF32 关闭。第二阶段的冻结 VAE 使用 BF16 计算，并把 LCPL 解码器因果缓存移到 CPU。

每个 DiT block 使用 activation checkpointing。原始分辨率下每卡逐条反向，4 条样本共享该卡本次更新的训练 progress。各条损失按样本数加权，仍每卡 4 条更新一次。CUDA DiT attention 使用支持 BF16 的融合 SDPA。Internal LCPL 在最多 5 个连续 latent 时间位置上取特征，前缀用于建立因果缓存。全局梯度裁剪阈值为 1.0。

启动脚本为第二阶段设置每卡 78 GiB 显存检查上限（PyTorch 分配器 73.5 GiB），开启可扩展内存段、CPU 优化器状态卸载和 latent 调度。两阶段均需在实际八卡环境预检。按 50 亿参数估算，一份完整 checkpoint 约 93 GiB，保留两个阶段并同时写入下一份 checkpoint 时预留约 280 GiB。

## 数据与环境

在 Linux x86-64 上准备 Git 和支持 CUDA 12.8 的 NVIDIA 驱动。安装脚本优先使用已有的 Python 3.12（需要 venv），缺少时用 Conda 创建项目内的环境。Conda 依次尝试南京大学镜像、中科大镜像和 conda-forge 官方源。可设置 `PCFLOW2_CONDA_CHANNEL` 单独指定一个源。在项目根目录运行：

```bash
bash scripts/setup_pcflow2.sh
bash scripts/train_pcflow_curriculum.sh
```

第一条命令创建项目本地 `.venv`、安装依赖、下载 Wan2.2-TI2V-5B 权重及 Magpie 分片和 held-out 验证素材，并生成 prompt 索引。第二条命令依次运行 Phase 1 和 Phase 2，第一阶段成功后自动进入第二阶段。第二阶段默认使用 8 张 GPU，每卡 78 GiB 设备预算。只核查本地资产时可运行 `bash scripts/setup_pcflow2.sh --check`。

默认使用清华 PyPI 镜像、南京大学 PyTorch CUDA 12.8 镜像、ModelScope 官方 Wan 权重和 HF-Mirror 的固定 Magpie revision。DiffSynth 优先从 GitCode 安装固定提交，镜像不可用时使用上游代码地址。可通过 `PYTHON_BIN`、`PIP_INDEX_URL`、`TORCH_INDEX_URL`、`DIFFSYNTH_GIT_URL` 、`PCFLOW2_CONDA_CHANNEL` 和 `HF_ENDPOINT` 覆盖下载或解释器设置。HF-Mirror 文件下载可能由上游 CDN 实际传输。数据量较大，重复运行会复用已下载的文件。

### 模型和数据目录

所有配置路径均相对于项目工作目录。可直接在 JSON 中改为自己的位置；启动脚本的缓存默认写入项目下 `.cache/`，也可通过 `TMPDIR`、`XDG_CACHE_HOME`、`TORCH_HOME`、`HF_HOME` 等环境变量覆盖。

```text
fastrender_large_pcflow_bs32/
├── configs/train_magpie_large_pcflow_b32.json
├── configs/magpie_all_shards.json
├── models/Wan2.2-TI2V-5B/        # setup 脚本下载原始模型 snapshot
└── data/FastRender/
    ├── train/magpie/             # setup 脚本下载 Magpie tar 分片
    ├── magpie_prompts.jsonl      # 运行 prompt_rewrite.py 生成
    └── validation/              # setup 脚本准备验证媒体
```

模型目录需要 DiT 的 safetensors index 与分片、`Wan2.2_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/` tokenizer。tar 样本包含同名前缀的 `condition.mp4`、`render.mp4`、`first_frame.png` 与 JSON 元数据。默认配置检查 30,597 条原始视频，并按 seed=42 稳定划分两个阶段。

完整目录格式、自制数据约定和代理类型见 [数据说明](docs/data.md)。本压缩包不含模型权重、训练数据、validation 媒体、checkpoint 或训练日志。

### 生成 FastRender 的 prompt 索引

```bash
python prompt_rewrite.py --config configs/train_magpie_large_pcflow_b32.json
```

脚本从 tar 元数据提取正文并进行确定性的文本整理，使用本地 tokenizer 统计 token 长度，输出到配置中的 `prompt_index`。代理类型标签与固定说明在编码前加入；切片继承原视频的正文和类型。

### 准备验证媒体

`validation.py` 是验证逻辑源码，保留在包内；历史生成视频和媒体文件不在包中。一键准备脚本会生成原生分辨率验证参考帧，并保留已有文件。按旧流程手动准备发布版素材也可使用：

```bash
python validation.py --config configs/train_magpie_large_pcflow_b32.json
```

不需要验证时，将配置中的 `validation` 设为 `null`。自备 case 时按 [数据说明](docs/data.md) 中的目录约定准备媒体并修改 `validation.cases`。

## 预检与启动

以下命令在项目根目录执行，使用已激活环境中的 `python`；也可通过 `PYTHON` 环境变量选择解释器。只在显式执行命令时启动训练，包内不含服务器专用队列或后台监控任务。

```bash
# CPU loss 测试，不需要模型权重、数据或 GPU
python -m unittest discover -s tests -p 'test_pcflow*.py' -v

# 第一阶段真实 batch 的两步 GPU 预检，更新仅在内存中保留
bash scripts/train_pcflow_curriculum.sh preflight short 2

# 先完成第一阶段，让 short/last 可供第二阶段载入
torchrun --standalone --nproc_per_node=8 train_large.py \
  --config configs/train_magpie_large_pcflow_b32.json train --stage short

# 第二阶段预检：检查真实 batch、LCPL 分支和 K=1 边界
bash scripts/train_pcflow_curriculum.sh preflight full 2

# 完成第二阶段
torchrun --standalone --nproc_per_node=8 train_large.py \
  --config configs/train_magpie_large_pcflow_b32.json train --stage full
```

完成环境预检后，新实验也可直接顺序运行两阶段：

```bash
bash scripts/train_pcflow_curriculum.sh train
```

预检不写 checkpoint 或验证视频。第二阶段预检存在 `short/last` 时会载入它；若尚未训练第一阶段，只能检查基础模型上的执行路径，不能替代阶段衔接验证。

默认输出为 `output/fastrender-pcflow2/{short,full}/`。第一阶段每 100 步、第二阶段每 50 步保存实况 DiT、EMA DiT 和各 rank 的训练状态，然后用 EMA 权重验证。写入完成后原子更新该阶段的 `last`，再删除上一份 checkpoint。第二阶段从第一阶段的实况 DiT 初始化，建立本阶段的 AdamW 和 EMA。第一阶段最终 checkpoint 会保留。验证视频按阶段和步数分目录，已完成的验证目录会直接复用，历史视频不随 checkpoint 轮换而删除。

中断后运行 `bash scripts/train_pcflow_curriculum.sh resume short` 或 `bash scripts/train_pcflow_curriculum.sh resume full`。恢复时从各 rank 的批次索引跳过已完成的批次。同配置和卡数下可恢复 AdamW、EMA、随机状态和预热步数。若从旧版仅有 DiT 的 checkpoint 继续，日志会标明优化器和随机状态重新初始化。

可选的单卡 decoder 特征一致性与反向检查需要自己准备模型和至少 17 帧、24 FPS 的视频：

```bash
python tests/check_pcflow_decoder.py \
  --model-dir models/Wan2.2-TI2V-5B \
  --video examples/input.mp4
```

一步推理默认优先选 EMA，传 `--weights live` 可显式选实况权重。代理和首帧需为原始 1344×768。

```bash
python train_large.py --config configs/train_magpie_large_pcflow_b32.json render \
  --checkpoint output/fastrender-pcflow2/full/last \
  --proxy examples/proxy.mp4 --reference examples/reference.png \
  --prompt "A camera moves through the scene." --proxy-type graybox \
  --steps 1 --output output/prediction.mp4
```

## 代码与参考

- `train_large.py`、`large_dit.py`：完整 DiT 的 FSDP2 训练与 checkpoint。
- `curriculum_bridge.py`：第一阶段原版 Large、第二阶段 PCFlow 的分派。
- `pcflow_bridge.py`、`pcflow_losses.py`、`pcflow_decoder.py`：PCFlow 目标与 Internal LCPL。
- `forward_precision.py` 管理 BF16 前向和重算。`fp32_adamw.py` 和 `training_microbatch.py` 管理参数更新与前向分组。
- `solar_pairs.py`、`prompt_rewrite.py`、`validation.py`：数据、文本与可选验证。

训练目标参考 [PCFlow 论文](https://arxiv.org/abs/2608.10544v1) 与 [官方实现](https://github.com/aiimaginglab/PCFlow)，参考 commit 为 `2028210a4252a088891744e35a6e47778c1d7266`。本项目将其损失适配到 Wan 视频模型，并保留原版 Large 的第一阶段、外层 `(1-p)` 权重和 K=1 设置，不是论文图像训练流程的完整复现。
