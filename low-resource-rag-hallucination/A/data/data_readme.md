# 数据集说明文档（成员A完整产出）
## 概述
本数据集面向低资源语言跨语言RAG幻觉抑制任务，聚焦**语义漂移现象**：实体两两配对(A,B)，二者语义高度相近；检索召回配对实体B的正确文档，但是与查询目标A实体不匹配，造成答非所问幻觉。
- 实体规模：**150组实体对，合计300个独立实体，知识库300条文档**
- 知识库语言：中文
- 查询语言：模拟蒙古语、维吾尔语拉丁转写(`low_resource_question`)
- 随机种子：seed=42全局固定，保证全组成员实验完全可复现。

## 文件清单
1. `knowledge_base.json`
> 完整知识库，每条文档对应一个独立实体。
字段说明：
- doc_id：文档唯一ID
- title：文档标题
- content：实体描述文本
- topic：当前文档对应的实体名称
- pair：实体对分组ID
- counterpart_entity：同组配对的易混淆实体（语义漂移负样本实体）
- is_trap：布尔标记；本数据集文档事实全部真实；is_trap标记该文档属于配对混淆实体。

2. `episodes.json`
> episode小样本数据集，包含1‑shot、5‑shot设置。
- seed：固定42
- 1_shot_episodes：1‑shot支持集episode列表
- 5_shot_episodes：5‑shot支持集episode列表
- support_set：支持集，全部采样正确实体文档，不会混入trap混淆实体
- ground_truth_doc_id：该查询对应的正确参考文档ID
- low_resource_question：低资源语言查询（模拟蒙/维语拉丁转写）

3. `traps.json`
> 对比学习正负样本对，**成员C直接读取构造InfoNCE/Triplet Loss**。
每条记录：
- pair_group：实体对分组
- positive_doc_id：正样本（目标实体文档）
- positive_topic：正样本实体
- negative_trap_doc_id：语义漂移负样本文档ID（配对混淆实体）
- negative_trap_topic：负样本实体名称

4. `class_mapping.json`
> topic实体字符串与数字index映射，供评测、Gradio Demo使用。

## 陷阱语义漂移机制说明
文档本身事实100%真实，没有编造虚假内容。
语义漂移产生机制：
> 查询目标实体A；双语向量检索召回同组配对实体B的文档；B文档事实完全正确，但是实体与查询目标不一致，答非所问，成为RAG幻觉来源。
> traps.json已经预先生成`(A文档，B文档)`正负样本对，C直接加载做对比重排。

## 使用约定
1. 小组所有人统一使用本套episodes.json，禁止自己重新随机采样生成episode。
2. traps.json为对比损失专用，每条正样本对应同组配对实体作为负样本。
3. low_resource_question为拉丁转写模拟低资源语言，可替换为真实蒙古语、维吾尔语文本。

## 交付输出物清单（成员A）
- knowledge_base.json
- episodes.json
- traps.json
- class_mapping.json
- data_readme.md
