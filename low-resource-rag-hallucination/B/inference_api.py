import torch
from typing import Tuple, List, Dict
from dual_encoder import DualEncoder
from baseline_rag import BaselineRAG
from llm_interface import LLMInterface


class InferenceAPI:
    def __init__(self, kb_path="../knowledge_base.json", top_k: int = 5):
        """
        统一推理入口，B模块对外唯一接口
        :param kb_path: A模块知识库json路径
        :param top_k: RAG返回top‑k文档数量
        """
        self.top_k = top_k
        # 复用组件
        self.encoder = DualEncoder()
        self.rag = BaselineRAG(kb_path=kb_path, top_k=top_k)
        self.llm = LLMInterface()

    def run(self, query: str) -> Tuple[
        torch.Tensor,
        List[Dict],
        str,
        float
    ]:

        query_feature = self.encoder.encode([query])

        # 2.标准RAG检索
        retrieved_docs = self.rag.retrieve(query, top_k=self.top_k)

        # 3.把检索到的文档作为上下文，执行RAG生成
        raw_llm_answer, confidence = self.llm.call_llm_with_context(query, retrieved_docs)

        return query_feature, retrieved_docs, raw_llm_answer, confidence


if __name__ == "__main__":
    # ============ 自测整套完整链路 ============
    api = InferenceAPI(kb_path="../knowledge_base.json", top_k=5)

    test_query = "蒙古国的草原戈壁地貌有什么特点？"
    print(f"用户输入query：{test_query}")
    print("-" * 80)

    query_feat, docs, rag_ans, conf = api.run(test_query)

    print(f"✅ query_feature shape: {query_feat.shape}")
    assert query_feat.shape == torch.Size([1, 768]), "问题特征必须是 [1,768]"

    print(f"\n📄 原始检索到 {len(docs)} 条文档：")
    for d in docs:
        print(f"doc_id:{d['doc_id']:8s} | score:{d['score']:.4f} | trap={d['is_trap']}")

    print(f"\n💬 RAG生成回答：\n{rag_ans}")
    print(f"📊 置信度 confidence: {conf:.3f}")

    # 字段完整性校验
    must_keys = {"doc_id", "score", "is_trap", "content"}
    for d in docs:
        assert must_keys.issubset(d.keys()), f"检索结果字段缺失: {d}"

    print("\n🎉 inference_api.py 完整链路自测全部通过！")
    print("👉 C模块拿到 query_feature + retrieved_docs 即可做对比重排/InfoNCE")
