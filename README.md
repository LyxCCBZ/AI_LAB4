# 当代人工智能作业四：Seq2Seq 模型的设计与实现

本工程在 Multi30k 英译德任务上实现并比较三类序列到序列模型：

- GRU Seq2Seq（无注意力）
- GRU Seq2Seq + Bahdanau 注意力
- 轻量 Transformer（可学习词嵌入、正弦位置编码、掩码自注意力、交叉注意力、前馈网络、残差连接与层归一化）

训练和测试始终使用数据集原有的 `train / validation / test` 划分。测试阶段统一计算 BLEU-1、BLEU-2、BLEU-4、ROUGE-L 和 BERTScore，其中 BERTScore 使用 `microsoft/deberta-large-mnli` 的默认参数并报告平均 F1。

## 目录

```text
configs/                 三个正式实验的配置
src/seq2seq_lab/         数据、模型、训练、评测、绘图和报告代码
scripts/                 PowerShell 批量运行脚本
tests/                   不使用外部数据的快速自检
report_latex/            课程 LaTeX 模板源文件、图表与字体
README.md                环境、训练、评测与复现说明
requirements.txt         Python 依赖清单
report.pdf               最终实验报告
```

## 环境

推荐 Python 3.12、PyTorch 2.7 或更新版本。Windows 下安装与 RTX 50 系列兼容的 CUDA wheel：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

`requirements.txt` 不重复声明 `torch`，避免普通 PyPI 镜像用 CPU wheel 覆盖已经安装的 CUDA 版本；BERTScore 使用与当前接口兼容的 Transformers 4.x。

验证 GPU：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 准备数据

大型模型与数据默认缓存到 `artifacts/cache`，训练输出默认写入 `artifacts/runs`。正式运行时建议把 `--project-root` 指向空间充足的数据盘。

```powershell
$env:PYTHONPATH = "src"
python -m seq2seq_lab.data prepare --config configs/gru_attention.yaml --project-root artifacts
```

该命令从 Hugging Face 读取 `bentrevett/multi30k`，生成训练集词表并保存处理后的数据。词表只由训练集统计，验证集和测试集不参与词表构造。

## 训练

```powershell
$py = "C:\Users\Administrator\seq2seq-env\Scripts\python.exe"
& $py -m seq2seq_lab.train --config configs/gru_attention.yaml --project-root Q:\Seq2Seq\artifacts --resume auto
```

将配置文件名替换为：

```text
configs/gru_no_attention.yaml
configs/gru_attention.yaml
configs/transformer.yaml
```

训练脚本在每个 epoch 结束后以原子方式保存 `last.pt`，并保留上一份有效检查点 `last_prev.pt`。验证 BLEU-4 提升时更新 `best.pt`。`--resume auto` 会检查检查点完整性与配置指纹，自动从最近的有效状态继续；重新连接云电脑后执行同一条命令即可。

批量训练：

```powershell
.\scripts\train_all.ps1 -Python "C:\Users\Administrator\seq2seq-env\Scripts\python.exe" -ProjectRoot "Q:\Seq2Seq\artifacts"
```

## 统一测试

```powershell
& $py -m seq2seq_lab.evaluate --config configs/gru_attention.yaml --project-root Q:\Seq2Seq\artifacts
```

评测结果保存在对应运行目录的 `test/` 中，包括：

```text
predictions.csv          源句、参考译文、生成译文及逐句指标
metrics.json             语料级 BLEU-1/2/4、ROUGE-L、BERTScore 平均 F1
evaluation_config.json   评测模型、分支和参数
```

若只需先检查生成结果而暂时不下载 DeBERTa：

```powershell
python -m seq2seq_lab.evaluate --config configs/transformer.yaml --project-root artifacts --skip-bertscore
```

正式提交的数据必须启用 BERTScore。

批量评测：

```powershell
.\scripts\evaluate_all.ps1 -Python $env:PYTHONPATH
```

## 图表与报告

最终提交的 `report.pdf` 由 `report_latex/main.tex` 编译得到，使用课程 LaTeX 模板排版，保留模板的页面设置、字号、行距、标题、图表标题和页眉页脚。

生成训练曲线、指标对比图、注意力热力图和 PDF 报告：

```powershell
$env:PYTHONPATH = "src"
python -m seq2seq_lab.report --project-root Q:\Seq2Seq\artifacts --output report
```

报告读取三个正式实验的真实 `history.json`、`test/metrics.json` 和问题配置，不会使用人为填写的指标。建议按以下顺序完成实验：

1. 跑通三个模型的训练与验证曲线。
2. 根据验证集结果调整学习率、dropout、标签平滑和注意力类型。
3. 固定最终配置，在测试集上统一评测一次。
4. 运行报告脚本，核对页数不超过 8 页。 

## 模型与训练设置

| 模型 | 编码器 | 解码器 | 关键设置 |
|---|---|---|---|
| GRU 无注意力 | 2 层单向 GRU | 2 层 GRU，固定上下文 | 共享词表、教师强制 |
| GRU 注意力 | 2 层单向 GRU | 2 层 GRU + Bahdanau 加性注意力 | 上下文随解码步动态更新，可输出注意力权重 |
| Transformer | 4 层编码器 | 4 层解码器 | `d_model=256`、8 头、前馈维度 1024、正弦位置编码、标签平滑 |

三者使用相同的词表、优化器、早停和评测程序，参数量通过维度与层数控制在相近量级：共享词表容量为 16,000 时，两个 GRU 模型约为 1130 万参数，Transformer 约为 1150 万参数。具体数值仍以实际词表和训练日志为准。

## 代码自检

自检不下载数据、不需要 GPU，使用小型合成批次检查三种模型的前向传播、损失反传、贪心生成和检查点保存：

```powershell
$env:PYTHONPATH = "src"
python tests/smoke_test.py
```

## 常见问题

- CUDA 不可用：确认安装的是带 `+cu128` 或更新 CUDA 后缀的 PyTorch，而不是普通 CPU wheel。
- 下载中断：重新执行相同命令。Hugging Face 与 PyTorch 缓存会复用已经完成的文件。
- 续训后曲线缺失：历史记录保存在检查点中，训练脚本会用检查点内的历史重写 `history.json`。
- 显存不足：优先减小配置中的 `batch_size`，Transformer 可从 96 调到 64，GRU 可从 128 调到 96。
- BERTScore 首次运行较慢：首次需要下载 DeBERTa-large；下载完成后可设置 `HF_HUB_OFFLINE=1` 离线评分。

## 提交

提交包只包含源码、配置、运行说明、报告和依赖清单，不包含 `artifacts`、数据集、DeBERTa 缓存或模型检查点。压缩包按课程要求命名为“学号_姓名_Seq2Seq.zip”。
