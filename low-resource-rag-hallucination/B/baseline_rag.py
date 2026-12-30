import json
import torch
from pathlib import Path
from dual_encoder import DualEncoder


class BaselineRAG:
    def __init__(self, kb_path: str = "../knowledge_base.json", top_k: int = 5):
        """
        标准RAG基线检索器
        :param kb_path: knowledge_base.json路径（A产出）
        :param top_k: 默认返回top‑k检索文档
        """
        self.kb_path = Path(kb_path)
        self.top_k = top_k
        self.encoder = DualEncoder()

        # 加载知识库
        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.knowledge_list = json.load(f)

        # 预提取文档信息
        self.doc_ids = []
        self.doc_contents = []
        self.doc_is_trap = []
        for item in self.knowledge_list:
            self.doc_ids.append(item["doc_id"])
            self.doc_contents.append(item["content"])
            self.doc_is_trap.append(item["is_trap"])

        # 全部知识库文档编码，得到文档向量库 [N,512]
        print("正在对知识库全部文档进行向量化 ...")
        self.doc_embeds = self.encoder.encode(self.doc_contents)
        print(f"知识库文档总数: {len(self.doc_embeds)}")

    def retrieve(self, query_text: str, top_k=None):
        """
        输入问题文本，执行Top‑K检索
        :param query_text: 用户查询字符串（低资源语言 / 中文均可）
        :param top_k: 可临时覆盖实例默认top_k
        :return: list[dict]
            [
                {"doc_id":"doc_001","score":0.912,"is_trap":False,"content":"xxx"},
                ...
            ]
        """
        if top_k is None:
            top_k = self.top_k

        # 问题编码 [1,512]
        query_embed = self.encoder.encode([query_text])

        # 计算余弦相似度（向量已经归一化，点积等价余弦相似度）
        sim_scores = torch.matmul(query_embed, self.doc_embeds.T).squeeze(0)  # shape [N]

        # 取top‑k索引
        top_values, top_indices = torch.topk(sim_scores, k=min(top_k, len(sim_scores)))

        result_list = []
        for score_val, idx in zip(top_values.tolist(), top_indices.tolist()):
            result_list.append({
                "doc_id": self.doc_ids[idx],
                "score": round(float(score_val), 4),
                "is_trap": self.doc_is_trap[idx],
                "content": self.doc_contents[idx]
            })
        return result_list


if __name__ == "__main__":
    # ===== 自测代码 =====
    rag = BaselineRAG(kb_path="../knowledge_base.json", top_k=5)

    test_query = "蒙古国的地理地貌特征"
    results = rag.retrieve(test_query)

    print(f"\n查询：{test_query}")
    print(f"返回检索结果数量：{len(results)}")
    print("-" * 70)
    for res in results:
        print(f"doc_id:{res['doc_id']} | score:{res['score']:.4f} | is_trap:{res['is_trap']}")
        print(f"content:{res['content'][:100]}...\n")

    # 断言校验字段完整性
    required_keys = {"doc_id", "score", "is_trap", "content"}
    for item in results:
        assert required_keys.issubset(item.keys()), f"返回字典缺少字段：{item}"

    print("✅自测通过，返回结果字段符合约定！")
