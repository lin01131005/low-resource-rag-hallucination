# 低资源语言场景下的幻觉抑制

基于 LaBSE、查询感知对比重排、Qwen1.5-1.8B-Chat 与逐主张事实校验的检索增强生成系统。

## 一、项目简介

本项目面向低资源语言查询检索中文知识库时的跨语言语义漂移、实体错配和证据不足问题。标准 RAG 可能召回“语义相似但实体错误”的文档，使生成模型围绕错误实体组织回答。

系统采用以下处理流程：

1. 使用 LaBSE 将低资源语言问题和中文文档编码到共享语义空间；
2. 首阶段召回 Top-15 候选文档；
3. 使用配对实体陷阱、真实检索噪声和随机噪声训练查询感知对比重排器；
4. 将重排后的 Top-5 文档输入 Qwen1.5-1.8B-Chat 生成回答；
5. 按事实主张检查回答与证据的语义支持关系；
6. 对证据充分的回答予以保留，对证据不足的回答执行安全拒答；明确矛盾时预留一次修正生成分支。

当前版本用于小规模算法验证与课程演示。事实校验结果属于自动代理评价，不等同于人工事实标注。

## 二、主要功能

- 跨语言候选文档召回；
- 1-shot 与 5-shot 查询感知对比重排；
- 真实 Qwen 模型生成；
- 逐主张事实校验；
- 证据不足安全拒答；
- 统一主实验评价与安全干预消融；
- Gradio 可交互演示；
- 数据隔离检查和实验结果导出。

## 三、仓库结构

```text
low-resource-rag-hallucination/
├── A/
│   └── data/
│       ├── knowledge_base.json       # 中文知识库
│       ├── episodes.json             # 查询与支持集配置
│       ├── traps.json                # 配对实体陷阱
│       ├── class_mapping.json        # 类别映射
│       └── data_readme.md            # 数据说明
├── B/
│   ├── baseline_rag.py               # 标准 RAG 检索基线
│   ├── dual_encoder.py               # LaBSE 编码器封装
│   ├── inference_api.py              # 检索与生成推理接口
│   ├── llm_interface.py              # Qwen 加载与生成接口
│   └── export_encoder_onnx.py        # 编码器 ONNX 导出脚本
├── splits/
│   ├── train_episodes.json           # 训练查询
│   ├── val_episodes.json             # 验证查询
│   ├── test_episodes.json            # 独立测试查询
│   ├── train_triples_1shot.json      # 1-shot 训练三元组
│   ├── train_triples_5shot.json      # 5-shot 训练三元组
│   ├── hard_negatives_train.json     # 训练困难负样本
│   └── isolation_check.json          # 数据隔离检查结果
├── results/
│   ├── evaluation_summary.csv        # 主实验汇总结果
│   └── evaluation_details.csv        # 主实验逐查询结果
├── contrastive_reranker.py           # 重排器训练与推理
├── fact_check.py                     # 逐主张事实校验
├── evaluate.py                       # 统一主实验评价
├── run_ablation.py                   # 安全干预消融实验
├── export_features_tsne.py           # t-SNE 特征可视化
├── demo_gradio.py                    # Gradio 演示入口
├── ablation_results.csv              # 消融实验汇总结果
├── ablation_details.csv              # 消融实验逐查询结果
├── requirements.txt                  # Python 依赖
└── README.md                         # 项目说明
```

模型权重、大型模型缓存、虚拟环境和运行缓存未包含在仓库中，需要按照下文生成或下载。

## 四、环境配置

推荐使用 Python 3.10 或更高版本。

在项目根目录执行：

```bash
python -m pip install -r requirements.txt
```

主要依赖包括：

- torch
- transformers
- sentence-transformers
- accelerate
- gradio
- numpy
- scikit-learn
- matplotlib

## 五、模型与数据准备

### 5.1 下载 LaBSE

代码默认从 `models/LaBSE` 读取本地模型。在项目根目录执行：

```bash
python -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('sentence-transformers/LaBSE'); m.save('models/LaBSE')"
```

验证模型是否可用：

```bash
python -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('models/LaBSE'); print(m.encode(['测试']).shape)"
```

预期输出为：

```text
(1, 768)
```

### 5.2 准备 Qwen

`B/llm_interface.py` 使用的生成模型为：

```text
Qwen/Qwen1.5-1.8B-Chat
```

首次运行主实验或 Demo 时需要下载模型。若终端显示进入模拟 fallback 模式，说明真实模型未加载成功，相应输出只能用于流程联调，不能作为真实模型实验结果。

### 5.3 准备训练脚本所需的根目录数据

训练脚本默认从项目根目录读取 `knowledge_base.json`、`episodes.json` 和 `traps.json`。原始数据仍保留在 `A/data`，在 Windows PowerShell 中执行以下复制命令：

```powershell
Copy-Item A\data\knowledge_base.json .
Copy-Item A\data\episodes.json .
Copy-Item A\data\traps.json .
```

这里使用复制而不是移动，因为主实验和 Demo 仍通过 `--data-dir A/data` 读取原始数据目录。

## 六、运行方法

以下命令均在项目根目录执行。

### 6.1 训练对比重排器

```bash
python contrastive_reranker.py
```

正常训练日志应包含：

```text
[C] Triples saved: 1shot=77, 5shot=132
```

运行后生成：

```text
reranker_1shot.pt
reranker_5shot.pt
splits/
val_ranking_*.json
```

若输出 `5shot=88`，说明使用的是未修正的旧版脚本，应检查当前 `contrastive_reranker.py` 是否来自本仓库。

### 6.2 运行统一主实验

```bash
python evaluate.py --data-dir A/data --shots 1 5 --num-episodes 0
```

该命令默认只评价 `splits/test_episodes.json` 中的独立测试查询，使用 Top-15 候选池和 Top-5 生成上下文。

输出文件：

```text
results/evaluation_summary.csv
results/evaluation_details.csv
```

`--eval-split all` 会包含训练查询，只能用于诊断，不能作为独立测试集结论。

### 6.3 运行安全干预消融

```bash
python run_ablation.py
```

输出文件：

```text
ablation_results.csv
ablation_details.csv
```

证据不足时系统直接安全拒答；只有明确检测到矛盾时才进入预留的一次修正生成分支。运行时干预决策不读取测试集正确文档标签。

### 6.4 生成 t-SNE 可视化

```bash
python export_features_tsne.py
```

输出文件：

```text
features_rerank.npz
tsne_coords_2d.npz
tsne_before_after.png
```

t-SNE 用于展示候选文档分布。由于 LaBSE 底层参数被冻结，该图不能作为“模型重新学习了正负样本特征分离”的证据。

### 6.5 启动 Gradio Demo

```bash
python demo_gradio.py --data-dir A/data
```

启动后访问：

```text
http://127.0.0.1:7860
```

Demo 支持：

- 输入低资源语言问题或选择示例；
- 切换 1-shot 与 5-shot 权重；
- 查看 Top-15 检索和对比重排结果；
- 对照原始名次、重排名次及两类分数；
- 查看 Top-5 证据文档和相关片段；
- 查看模型草稿、事实校验状态与最终回答；
- 展示证据不足时的安全拒答。

CPU 上首次加载模型和生成回答需要等待，不要同时重复启动多个 Demo 进程。

## 七、实验数据与隔离

当前数据规模如下：

| 数据组成 | 数量或设置 |
|---|---:|
| 中文知识库文档 | 324 篇 |
| 跨语言查询 | 30 条 |
| 配对陷阱记录 | 324 条 |
| 训练查询 | 11 条 |
| 验证查询 | 10 条 |
| 独立测试查询 | 9 条 |
| 1-shot 训练三元组 | 77 条 |
| 5-shot 训练三元组 | 132 条 |
| 随机种子 | 42 |

训练、验证和测试按实体对进行隔离。`splits/isolation_check.json` 记录了查询 ID、正确文档 ID 和 `pair_group` 的交集检查结果。

## 八、主要实验结果

### 8.1 独立测试集排序结果

以下为 1-shot 配置下 9 条独立测试查询的结果：

| 方法 | Top-1 | MRR | Recall@5 |
|---|---:|---:|---:|
| 标准 RAG | 22.22% | 25.93% | 33.33% |
| 查询感知对比重排 | 33.33% | 33.33% | 33.33% |

重排使 Top-1 提高 11.11 个百分点、MRR 提高 7.41 个百分点，但 Recall@5 没有变化。这说明重排改善了候选池内部的证据顺序，并没有扩大首阶段召回的正确文档集合。

验证集上的排序结果并未同步提高，因此上述测试集提升应解释为特定划分上的局部结果，而不是稳定泛化收益。

### 8.2 安全干预消融结果

以下为 1-shot 配置下 9 条独立测试查询的结果：

| 配置 | 幻觉率 | 整体准确率 | 拒答率 | 覆盖率 | 选择性准确率 |
|---|---:|---:|---:|---:|---:|
| 标准 RAG | 66.67% | 33.33% | 0.00% | 100.00% | 33.33% |
| 只重排 | 66.67% | 33.33% | 0.00% | 100.00% | 33.33% |
| 重排＋事实校验 | 33.33% | 33.33% | 33.33% | 66.67% | 50.00% |

加入事实校验后，幻觉率下降 33.33 个百分点，选择性准确率提高 16.67 个百分点，但覆盖率下降 33.33 个百分点，整体准确率未提高。该结果体现的是可靠性—覆盖率权衡，不能表述为系统全面优于基线。

完整结果见：

- `results/evaluation_summary.csv`：原生 LLM、标准 RAG 和对比式 RAG 的 1-shot／5-shot 主实验汇总；
- `results/evaluation_details.csv`：主实验逐查询明细；
- `ablation_results.csv`：安全干预消融汇总；
- `ablation_details.csv`：安全干预消融逐查询明细。

## 九、评价口径

- 首阶段检索使用低资源语言查询；重排阶段使用与查询对齐的 `zh_question` 字段；
- Top-1、MRR 和 Recall@5 用于评价正确文档的排序与召回情况；
- 主实验中的准确回答需要通过正确参考文本的逐主张支持校验；对于 RAG，还要求正确文档进入实际 Top-5 生成上下文；
- 幻觉率、整体准确率和原生 LLM 结果均为自动代理口径，不是人工事实正确性标注；
- 安全拒答不计为事实幻觉，但也不计为正确回答；
- 选择性准确率只在实际给出事实性回答的样本上计算；
- 测试集只有 9 条查询，每 1 条样本约对应 11.11 个百分点，结果波动较大。

## 十、当前局限

1. 测试规模较小，现有结果不支持统计显著性或强泛化结论；
2. 查询主要为模拟低资源语言的拉丁转写，尚未覆盖真实文字、代码混合和真实用户表达；
3. 首阶段召回仍是主要瓶颈，正确文档未进入候选池时，重排和事实校验无法生成正确答案；
4. 事实校验主要依赖 LaBSE 相似度，不能可靠识别所有数字、否定和复杂逻辑冲突；
5. 重排依赖对齐中文问题，在缺少该字段的真实应用中需要直接评估低资源查询重排或引入查询翻译；
6. 5-shot 未带来稳定的生成端汇总指标收益；
7. ONNX 导出脚本已提供，但仓库未包含经过加载验证的 ONNX 文件及运行时精度、端到端延迟对照结果。

## 十一、常见问题

### 1. 找不到 LaBSE

确认 `models/LaBSE` 内存在模型配置、分词器和权重文件，而不是只有空目录。若尚未下载，请执行第 5.1 节的命令。

### 2. 找不到两套重排权重

先完成数据准备并运行：

```bash
python contrastive_reranker.py
```

`reranker_1shot.pt` 和 `reranker_5shot.pt` 由训练脚本生成，不要手动创建空文件。

### 3. 训练时找不到根目录 JSON

按照第 5.3 节，将 `A/data` 中的三个 JSON 文件复制到项目根目录，同时保留 `A/data` 中的原文件。

### 4. Qwen 进入模拟 fallback 模式

检查网络、模型名称、Transformers 和 Accelerate 安装情况。只有真实 Qwen 加载成功的输出才能作为本项目的真实生成实验结果。

### 5. CPU 运行缓慢或出现内存、磁盘压力

关闭其他高内存程序，等待当前任务完成，不要同时启动多个训练、评价或 Demo 进程。
