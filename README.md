# FastRender Large · PCFlow（BS=32）

基于 Wan2.2 TI2V-5B 的代理视频到 RGB 视频训练代码。输入逐帧对齐的结构代理、RGB 首帧和文本，训练完整 DiT；VAE 与文本编码器保持冻结。代理类型支持 `graybox`、`semantic`、`depth` 和 `coarse_mesh`。

本包对应两阶段全局 batch 均为 **32** 的旧版 PCFlow：第一阶段保留原版 Large latent loss，第二阶段使用 **LCFM + Internal LCPL**。默认 K=1，验证与推理均使用一步 Euler 更新。

| 配置 | 第一阶段 `short` | 第二阶段 `full` |
| --- | --- | --- |
| 原始视频数 | 9,600 | 20,997 |
| 训练片段 | 每条原视频分为 5 段，补齐到 33 帧 | 158 帧完整视频，补齐到 161 帧 |
| 分辨率 / 帧率 | 576×320 / 24 FPS | 576×320 / 24 FPS |
| GPU / 每卡 batch | 8 / 4 | 8 / 4 |
| 全局 batch / 梯度累积 | 32 / 1 | 32 / 1 |
| loss 前向分组 | 每卡一次处理 4 条 | 每卡分为 2+2，两次反向后更新一次 |
| 优化器步数 | 1,500 | 1,200 |
| 学习率 | 2e-5 | 1e-5 |
| progress | 50% 取 p=0，其余均匀采样 [0,1) | 均匀采样 [0,0.95) |
| 训练目标 | `(1-p) × latent endpoint MSE` | `(1-p) × [LCFM + λ(p) × LCPL]` |

第二阶段 `LCFM = endpoint consistency MSE + 0.001 × velocity consistency MSE`，`λ(p)=max(0,p-0.5)`。Internal LCPL 比较 student 与 teacher 在冻结 Wan decoder 五层上的归一化特征，原始层权重为 `[1, 0.5, 0.25, 0.125, 1]`，计算前归一化。它不使用外部 LPIPS、DISTS 或图像梯度损失，也不使用梯度对齐。方程、取层与视频时间窗口适配见 [loss 说明](docs/pcflow_losses.md)。

## 显存与参数更新

DiT 按 BF16 加载，通过 FSDP2 在 8 张卡之间分片；通信与前向使用 BF16。分片上的 AdamW 一阶、二阶状态和更新计算使用 FP32，更新结果写回 BF16 参数，避免直接用 BF16 执行小幅参数加减。

每个 DiT block 使用 activation checkpointing。第二阶段保留每卡 4 条视频，但将 loss 前向分成两组，每组 2 条；两组梯度按样本数加权合并，保持全局 batch=32。Internal LCPL 在连续的最多 5 个 latent 时间窗口内取特征，前缀用于建立因果缓存。全局梯度裁剪阈值为 1.0。

配置的显存上限为每卡 75 GiB，面向 8 张约 80 GiB 显存的 GPU。这个数值是运行时检查阈值；实际占用取决于输入、驱动和库版本，迁移环境后应先执行预检。

## 数据与环境

建议使用 Linux、Python 3.12 和匹配的 NVIDIA 驱动。先为目标 CUDA 环境安装 `requirements.txt` 指定版本的 PyTorch 与 torchvision，再安装其余依赖：

```bash
cd fastrender_large_pcflow_bs32
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 模型和数据目录

所有配置路径均相对于项目工作目录。可直接在 JSON 中改为自己的位置；启动脚本的缓存默认写入项目下 `.cache/`，也可通过 `TMPDIR`、`XDG_CACHE_HOME`、`TORCH_HOME`、`HF_HOME` 等环境变量覆盖。

```text
fastrender_large_pcflow_bs32/
├── configs/train_magpie_large_pcflow_b32.json
├── configs/magpie_all_shards.json
├── models/Wan2.2-TI2V-5B/        # 自行准备原始模型 snapshot
└── data/FastRender/
    ├── train/magpie/             # 自行准备 Magpie tar 分片
    ├── magpie_prompts.jsonl      # 运行 prompt_rewrite.py 生成
    └── validation/              # 可选验证媒体，包内不提供
```

模型目录需要 DiT 的 safetensors index 与分片、`Wan2.2_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/` tokenizer。tar 样本包含同名前缀的 `condition.mp4`、`render.mp4`、`first_frame.png` 与 JSON 元数据。默认配置检查 30,597 条原始视频，并按 seed=42 稳定划分两个阶段。

完整目录格式、自制数据约定和代理类型见 [数据说明](docs/data.md)。本压缩包不含模型权重、训练数据、validation 媒体、checkpoint 或训练日志。

### 生成 FastRender 的 prompt 索引

```bash
python prompt_rewrite.py --config configs/train_magpie_large_pcflow_b32.json
```

脚本从 tar 元数据提取正文并进行确定性的文本整理，使用本地 tokenizer 统计 token 长度，输出到配置中的 `prompt_index`。代理类型标签与固定说明在编码前加入；切片继承原视频的正文和类型。

### 准备验证媒体

`validation.py` 是验证逻辑源码，保留在包内；历史生成视频和媒体文件不在包中。需要默认 Magpie 验证集时可显式下载：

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

默认输出为 `output/fastrender-large-pcflow/{short,full}/`。每 100 个 optimizer step 保存一次 checkpoint 并运行已配置的 validation；先完整保存新 checkpoint，再删除旧 checkpoint。第二阶段第一次保存成功后会删除第一阶段 checkpoint。所有历史 validation 目录保留。

中断后可以在对应阶段的 `train` 命令后追加 `--resume`。继承的 checkpoint 格式只保存 DiT 权重，不包含 optimizer 或 RNG 状态，因此恢复时会重建优化器。

可选的单卡 decoder 特征一致性与反向检查需要自己准备模型和至少 17 帧、24 FPS 的视频：

```bash
python tests/check_pcflow_decoder.py \
  --model-dir models/Wan2.2-TI2V-5B \
  --video examples/input.mp4
```

一步推理示例，模型、媒体和 checkpoint 均需自行准备：

```bash
python train_large.py --config configs/train_magpie_large_pcflow_b32.json render \
  --checkpoint output/fastrender-large-pcflow/full/last \
  --proxy examples/proxy.mp4 --reference examples/reference.png \
  --prompt "A camera moves through the scene." --proxy-type graybox \
  --steps 1 --output output/prediction.mp4
```

## 代码与参考

- `train_large.py`、`large_dit.py`：完整 DiT 的 FSDP2 训练与 checkpoint。
- `curriculum_bridge.py`：第一阶段原版 Large、第二阶段 PCFlow 的分派。
- `pcflow_bridge.py`、`pcflow_losses.py`、`pcflow_decoder.py`：PCFlow 目标与 Internal LCPL。
- `bf16_adamw.py`、`training_microbatch.py`：更新精度与前向分组。
- `solar_pairs.py`、`prompt_rewrite.py`、`validation.py`：数据、文本与可选验证。

训练目标参考 [PCFlow 论文](https://arxiv.org/abs/2608.10544v1) 与 [官方实现](https://github.com/aiimaginglab/PCFlow)，参考 commit 为 `2028210a4252a088891744e35a6e47778c1d7266`。本项目将其损失适配到 Wan 视频模型，并保留原版 Large 的第一阶段、外层 `(1-p)` 权重和 K=1 设置，不是论文图像训练流程的完整复现。
