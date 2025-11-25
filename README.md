## 中文情感分析（BERT）毕业设计项目

本项目提供一个基于 BERT 的中文情感分析完整实现，包含数据加载、训练、评估与推理脚本，默认使用 `hfl/chinese-bert-wwm-ext` 或 `bert-base-chinese` 作为基础模型。

### 环境准备（Windows PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt

# 如若 torch 安装失败，请参考官方说明安装适配版本：
# https://pytorch.org/get-started/locally/
```

### 结构

```
bishe_grad/
  data/
    sample/  # 示例小数据集（可直接运行）
  src/
    config.py
    utils.py
    data.py
    metrics.py
    train.py
    infer.py
  requirements.txt
  README.md
```

### 训练（使用内置示例数据）

```powershell
python -m src.train --dataset_dir data/sample --model_name hfl/chinese-bert-wwm-ext --output_dir outputs/wwm
```

常用可选参数（更多见 `python -m src.train -h`）：
- `--num_epochs 3` 训练轮次
- `--batch_size 16` 单卡 batch size（训练/验证一致）
- `--lr 0.05` 学习率（默认已改为 0.05）
- `--max_length 256` 最大序列长度

新增：
- `--tokenize_by_word` 中文按词切分（默认开启，使用 jieba）
- `--segmenter jieba` 分词器选择（当前支持 jieba）
- `--tune` 开启简易超参调参（网格/随机子集）
- `--tune_trials 6` 调参试验次数上限（默认 6）
- `--tune_max_epochs 2` 调参阶段每次试验的训练轮数（默认 2）

训练结束后，最佳权重将保存在 `outputs/.../best/`。

### 推理

零参数（默认使用 `outputs/wwm/best` 与 `data/sample/test.csv`）：
```powershell
python -m src.infer
```

单句推理：
```powershell
python -m src.infer --checkpoint_dir outputs/wwm/best --text "这个产品真的很好用"
```

批量推理（CSV，需包含 `text` 列）：
```powershell
python -m src.infer --checkpoint_dir outputs/wwm/best --input_file data/sample/test.csv --output_file preds.csv
```

### 使用自有数据集

准备三个 CSV：`train.csv`、`dev.csv`、`test.csv`，列名：`text,label`，标签为整数（如 0/1）。目录结构示例：

```
data/chnsenticorp/
  train.csv
  dev.csv
  test.csv
```

训练指令：
```powershell
python -m src.train --dataset_dir data/chnsenticorp --output_dir outputs/chn
```

### 常见问题
- 若 GPU/加速不可用，脚本会自动在 CPU 上运行（速度较慢）。
- Torch 安装失败时，请先单独安装 PyTorch，再 `pip install -r requirements.txt`。

### 许可证
仅用于教学与科研示例用途，请遵循相应预训练模型与数据集的许可证。


