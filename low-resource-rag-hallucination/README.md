# 低资源语言幻觉抑制：基于对比式检索增强的文本生成方案

## 一、项目简介

本项目面向低资源语言问答中的跨语言语义漂移问题。标准 RAG 可能召回“语义相似但实体错误”的文档，导致生成答非所问。系统通过以下流程降低无依据输出：

1. 使用 LaBSE 将低资源语言问题与中文知识库映射到共享语义空间；
2. 构造配对陷阱、真实 Top-K 检索噪声和随机噪声，训练查询感知的对比式重排器；
3. 分别训练并保存 1-shot／5-shot 重排器权重；
4. 使用重排后的 Top-5 文档调用真实 Qwen 生成答案；
5. 使用事实校验分支检查回答的证据支持情况；
6. 证据不足时安全拒答，明确检测到矛盾时才尝试一次修正生成。

当前版本主要用于小规模算法验证与课程演示，不应将自动语义校验结果解释为人工事实标注。

## 二、核心结果

### 2.1 独立测试集上的排序结果

当前严格按实体对划分训练、验证和测试，测试集为 9 条。

| 指标 | 标准 RAG | 对比式重排 |
|---|---:|---:|
| Top-1 | 0.2222 | 0.3333 |
| Recall@5 | 0.3333 | 0.3333 |
| MRR | 0.2593 | 0.3333 |

重排改善了 Top-1 和 MRR，但未扩大 Recall@5 的正确文档集合。

### 2.2 安全干预消融结果

| 配置 | Top-1 | Recall@5 | MRR | 幻觉率 | 整体准确率 | 拒答率 | 覆盖率 | 选择性准确率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.2222 | 0.3333 | 0.2593 | 0.6667 | 0.3333 | 0.0000 | 1.0000 | 0.3333 |
| rerank_only | 0.3333 | 0.3333 | 0.3333 | 0.6667 | 0.3333 | 0.0000 | 1.0000 | 0.3333 |
| rerank_factcheck | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.6667 | 0.5000 |

指标说明：

- 安全拒答不计为事实幻觉，但也不计为正确回答；
- `coverage` 表示仍给出事实性回答的比例；
- `selective_accuracy` 只在实际回答的样本中计算支持准确率；
- 幻觉率下降伴随覆盖率下降，属于可靠性—覆盖率权衡，不代表所有回答质量均提高；
- 测试集仅 9 条，每 1 条对应约 11.11 个百分点，统计波动较大。

## 三、推荐目录结构

```text
lowresource-rag-hallucination/
├── A/
│   └── data/
│       ├── knowledge_base.json
│       ├── episodes.json
│       ├── traps.json
│       └── class_mapping.json
├── B/
│   ├── baseline_rag.py
│   ├── dual_encoder.py
│   ├── inference_api.py
│   ├── llm_interface.py
│   └── export_encoder_onnx.py
├── models/
│   └── LaBSE/
├── splits/
│   ├── train_episodes.json
│   ├── val_episodes.json
│   ├── test_episodes.json
│   ├── train_triples_1shot.json
│   ├── train_triples_5shot.json
│   ├── hard_negatives_train.json
│   └── isolation_check.json
├── results/
│   ├── evaluation_summary.csv
│   └── evaluation_details.csv
├── contrastive_reranker.py
├── fact_check.py
├── evaluate.py
├── run_ablation.py
├── export_features_tsne.py
├── demo_gradio.py
├── features_rerank.npz
├── tsne_coords_2d.npz
├── tsne_before_after.png
├── ablation_results.csv
├── ablation_details.csv
├── reranker_1shot.pt
├── reranker_5shot.pt
└── README.md
```

根目录下的旧压缩包、`C/`、`C二次修改/` 仅可作为备份，不是当前运行入口。运行时应以本 README 列出的根目录脚本为准。

## 四、环境与模型

### 4.1 Python 依赖

推荐 Python 3.10+，并确保安装：

```bash
python -m pip install torch transformers sentence-transformers accelerate gradio numpy scikit-learn matplotlib
```

如果下载依赖较慢，可使用镜像：

```bash
python -m pip install torch transformers sentence-transformers accelerate gradio numpy scikit-learn matplotlib -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 4.2 本地 LaBSE

默认位置：

```text
models/LaBSE
```

联网下载并保存：

```bash
python -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('sentence-transformers/LaBSE'); m.save('models/LaBSE')"
```

如果 Hugging Face 官方站点连接超时，可在同一个 PowerShell 窗口设置：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_ETAG_TIMEOUT = "30"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "120"
```

验证模型：

```bash
python -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('models/LaBSE'); print(m.encode(['测试']).shape)"
```

预期输出：`(1, 768)`。

### 4.3 真实 Qwen

`B/llm_interface.py` 中应使用：

```python
MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"
```

若终端出现“开启模拟 fallback 模式”，说明真实 LLM 未加载成功，相关输出只能用于流程联调，不能作为真实模型实验结果。

## 五、运行顺序

### 第一步：准备数据

训练脚本默认从项目根目录读取三个 JSON。如果原始数据位于 `A/data`，先复制，不移动原文件：

```powershell
Copy-Item A\data\knowledge_base.json .
Copy-Item A\data\episodes.json .
Copy-Item A\data\traps.json .
```

### 第二步：生成划分、硬负样本、三元组和两套权重

```bash
python contrastive_reranker.py
```

正常日志应包含：

```text
[C] Triples saved: 1shot=77, 5shot=132
```

并生成：

```text
reranker_1shot.pt
reranker_5shot.pt
splits/
val_ranking_*.json
```

若显示 `5shot=88`，说明误用了未修正的旧版脚本。

### 第三步：统一主实验评测

```bash
python evaluate.py --data-dir A/data --shots 1 5 --num-episodes 0
```

默认仅使用 `splits/test_episodes.json`，采用 Top-15 候选池和 Top-5 生成上下文。

输出：

```text
results/evaluation_summary.csv
results/evaluation_details.csv
```

`--eval-split all` 会包含训练查询，只能用于诊断，不得作为独立测试结论。

### 第四步：运行安全干预消融

```bash
python run_ablation.py
```

输出：

```text
ablation_results.csv
ablation_details.csv
```

证据不足时执行安全拒答；只有明确矛盾时才触发一次修正生成。运行时干预决策不读取测试集正确文档标签。

### 第五步：生成 t-SNE 可视化

```bash
python export_features_tsne.py
```

输出：

```text
features_rerank.npz
tsne_coords_2d.npz
tsne_before_after.png
```

t-SNE 用于展示候选文档分布。由于 LaBSE 底层参数被冻结，该图不能作为“模型重新学习了正负样本特征分离”的证据。

### 第六步：启动 Gradio Demo

```bash
python demo_gradio.py --data-dir A/data
```

默认访问：

```text
http://127.0.0.1:7860
```

Demo 支持：

- 低资源语言问题输入与示例选择；
- 1-shot／5-shot 权重切换；
- Top-15 检索、对比重排与 Top-5 生成；
- 原始名次、重排名次和两类分数对照；
- 运行时事实校验、证据片段和模型草稿查看；
- 证据不足时安全拒答；
- 明确矛盾时一次修正生成。

CPU 上首次加载和生成需要等待，不要重复启动多个 Demo 进程。

## 六、数据与接口约定

- 全局随机种子：`seed=42`；
- LaBSE 输出特征维度：768；
- 原始候选池：Top-15；
- 生成上下文：Top-5；
- 检索文档字段：`doc_id、score、is_trap、content`；
- 重排后新增：`rerank_score、orig_rank、rerank_rank`；
- 训练三元组字段：`query_id、query_text、positive_doc_id、negative_doc_id、negative_type`；
- 真实检索噪声额外保存：`retrieval_rank、retrieval_score`；
- 事实校验状态：`supported、contradicted、insufficient_evidence`。

`FactChecker.check()` 返回字典，主要字段包括：

```text
status
is_hallucination
max_sim
evidence_doc_id
evidence_snippet
claim_results
message
```

`check_triple()` 仅用于兼容旧三元组调用。新代码应显式读取字典字段。

## 七、实验口径与局限性

1. 当前独立测试集只有 9 条，结果仅用于小规模验证，不能据此声称强泛化能力。
2. 训练、验证和测试按 `pair_group` 隔离；`splits/isolation_check.json` 保存交集检查结果。
3. B 的标准检索召回率仍是主要瓶颈。正确文档未进入候选池时，重排器无法恢复该文档。
4. 事实校验仍以 LaBSE 语义支持和主张拆分为基础，未引入完整 NLI 模型；阈值仍需在带人工标签的数据上进一步校准。
5. 自动 `accuracy` 和 `hallucination_rate` 是代理指标，不等同于人工事实正确性标注。
6. 安全拒答降低无依据输出，但会降低回答覆盖率，应同时报告 `abstention_rate` 和 `coverage`。
7. 当前 1-shot／5-shot 的生成端汇总指标相同，不能据此声称更多支持信息带来了稳定收益。
8. t-SNE 的重排前后坐标分别独立计算，不能直接比较绝对位置，也不能证明特征空间被重新学习。

## 八、常见问题

### 1. 缺少 Python 模块

使用与运行脚本相同的 Python 安装：

```bash
python -m pip install sentence-transformers transformers accelerate gradio matplotlib scikit-learn
```

### 2. 找不到 LaBSE

确认 `models/LaBSE` 内存在模型配置、分词器和权重文件，而不是只有空目录。

### 3. 找不到两套 `.pt`

先运行：

```bash
python contrastive_reranker.py
```

权重由训练自动生成，不要手动创建空文件。

### 4. 找不到根目录 JSON

执行：

```powershell
Copy-Item A\data\knowledge_base.json .
Copy-Item A\data\episodes.json .
Copy-Item A\data\traps.json .
```

### 5. `B/baseline_rag.py` 读取知识库失败

确认文件中使用的是普通英文连字符：

```python
encoding="utf-8"
```

不要写成包含 Unicode 连字符的 `utf‑8`。

### 6. LLM 进入 fallback

检查模型名称、网络、Hugging Face 镜像和 `accelerate`。只有终端显示真实模型加载成功，才能将结果标记为非模拟。

### 7. CPU 运行缓慢或出现磁盘卸载警告

关闭其他高内存程序，等待当前进程完成，不要同时启动多个训练或 Demo 进程。硬负样本构造和排序验证已改为纯检索，不需要调用 Qwen。

## 九、分工与整合记录

- 成员 A：知识库、跨语言问题、陷阱数据、episodes 和类别映射；
- 成员 B：双语编码器、标准 RAG、原生 LLM 接口、ONNX 导出与延迟测试；
- 成员 C：对比式重排、事实校验、消融与可视化；
- 成员 D：统一评测、实验口径修正、接口适配、安全干预、Gradio Demo 与交付整合。

最终报告和 PPT 应使用当前统一环境产生的 CSV、图像和 Demo 截图，不与早期 fallback 模拟结果混用。
