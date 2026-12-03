# DiffuSeq-SID

本仓库包含 DiffuSeq-SID，以及从 Beauty 物品特征训练 RQ-VAE、导出 SID、训练生成器和评估所需的最小代码。运行时不依赖其他实验主库或参考仓库。

**仓库不包含数据、预生成 SID、模型权重或其他 baseline。**模型的精确定义见 [DESIGN.md](DESIGN.md)。

## 1. 安装环境

```bash
git clone https://github.com/jtLiu001/diffuSeq-SID.git
cd diffuSeq-SID

conda create -n diffuseq-sid python=3.9 -y
conda activate diffuseq-sid
python -m pip install -r requirements.txt
```

请根据机器的 CUDA 版本安装兼容的 PyTorch；也可以复用已满足 `requirements.txt` 的现有环境。安装后检查：

```bash
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available())"
```

参考验证环境为 Python 3.9、PyTorch 2.6、Transformers 4.55、NumPy 1.26 和 CUDA 12.4；这些具体小版本不是强制要求。本文后续命令均假设已经激活环境，并在仓库根目录执行。

只有从原始文本重新生成物品特征时，才额外需要 `sentence-transformers` 和本地可用的 `sentence-transformers/sentence-t5-xl` 模型；RQ-VAE 与生成器训练本身不需要它。

## 2. 准备 Beauty 数据

原始目录 `data/raw/beauty/` 至少包含 `sequential_data.txt` 和 `datamaps.json`。生成序列数据：

```bash
python scripts/prepare_beauty.py \
  --raw-dir data/raw/beauty \
  --output data/processed/beauty_sequences.pt
```

RQ-VAE 还需要 `[12101, 768]` 的物品特征，行号必须是零基原始物品 ID。校验已有 `.npy／.npz／.pt` 特征并转成标准格式：

```bash
python scripts/prepare_item_features.py \
  --input external/beauty_item_features.npy \
  --output data/processed/beauty_item_features.npy
```

若目录中还有 `meta.json.gz`，也可从文本重新编码：

```bash
python scripts/prepare_item_features.py \
  --raw-dir data/raw/beauty \
  --output data/processed/beauty_item_features.npy
```

## 3. 从头训练 RQ-VAE 并导出 SID

默认配置对应 Beauty 原配方：三层 RQ、每层 256 码、50,000 步、rotation trick、k-means 初始化。默认使用可用 GPU。

```bash
CUDA_VISIBLE_DEVICES=0 python train_rqvae.py \
  --config configs/beauty_rqvae_50k.json \
  --features data/processed/beauty_item_features.npy \
  --output-dir runs/rqvae_beauty_50k
```

导出三位语义码和一位碰撞后缀，生成 DiffuSeq-SID 可直接读取的资产目录：

```bash
CUDA_VISIBLE_DEVICES=0 python export_sid.py \
  --checkpoint runs/rqvae_beauty_50k/checkpoint_final.pt \
  --features data/processed/beauty_item_features.npy \
  --output-dir assets/beauty_rqvae_custom
```

续训：

```bash
CUDA_VISIBLE_DEVICES=0 python train_rqvae.py \
  --features data/processed/beauty_item_features.npy \
  --resume runs/rqvae_beauty_50k/checkpoint_final.pt \
  --steps 60000 --output-dir runs/rqvae_beauty_50k
```

## 4. 训练与评估 DiffuSeq-SID

默认生成器配置为 `clean`、完整前缀、1,000 步、batch 1024、T32 `trunc_lin`、合法物品联合 CE：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --data data/processed/beauty_sequences.pt \
  --asset-dir assets/beauty_rqvae_custom \
  --output-dir runs/diffuseq_sid_clean
```

将 `--context-mode clean` 改为 `none` 或 `renoise` 可切换条件状态。正式实验可在配置文件中调整步数和评估频率；当前管线没有早停。

评估普通链和 clean beam：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint runs/diffuseq_sid_clean/checkpoint_final.pt \
  --users 128 --batch-size 128 --nfe 20 --beam-size 20 \
  --modes clean --output runs/diffuseq_sid_clean/evaluation.json
```

注意：`T=32、nfe=20` 时跳步间隔为 1，普通链和 beam 实际访问 32 个反向状态；beam 在其中 4 个状态固定码。

## 5. 快速检查

无需 Beauty 数据或已有权重。分词器 smoke 默认使用可用 GPU，覆盖两步训练、续训到第 3 步、SID 导出和严格加载：

```bash
python scripts/check_independence.py
PYTHONDONTWRITEBYTECODE=1 python tests/tokenizer_smoke_test.py
PYTHONDONTWRITEBYTECODE=1 python tests/smoke_test.py
```

上述检查已在参考验证环境通过。合成 RQ smoke 的最终 loss 为 `13.13794994354248`；该数值只用于证明前反向和保存加载链路，不代表 Beauty 效果。

此前独立生成器已完成 clean 1,000 步复验：512 人普通链 R@20 为正常历史 `0.00390625`、打乱历史 `0.001953125`，与旧实现的低命中结果基本一致。**当前模型在 Beauty 上仍未取得有效推荐结果，本仓库不是性能修复版。**

## 6. 输出与边界

- RQ checkpoint：`checkpoint_XXXXXX.pt`、`checkpoint_final.pt`、`history.json`。
- SID 资产：`cached_ids.npy`、`model_config.json`、`asset.json`。
- 生成器 checkpoint 包含模型、优化器、scheduler、RNG、固定 SID 和配置。
- 当前仍是连续高斯扩散、加和物品分数、合法物品联合归一化；不是全秩物品头、离散吸收态扩散或 TIGER 式链式分解。
- 训练揭示真实 SID，beam 固定模型预测 SID，暴露差异仍存在。
- 仅支持单进程、单 GPU、FP32；不承诺跨硬件逐位一致。
