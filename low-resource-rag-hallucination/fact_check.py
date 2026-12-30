"""
成员C：事实一致性校验分支（二次返工版）
P1-1 修正：
- max_sim <= 0.35 不再直接判 contradicted，低相似度一律归 insufficient_evidence；
- contradicted 仅用于明确规则冲突（如答案否定/数字冲突可后续扩展 NLI），当前保守处理；
- 修复证据索引 bug：先比较 best_sim 再更新 best_doc_idx 和 max_sim_all；
- q00 类：正确文档未进入参考上下文 -> insufficient_evidence；
- 三状态 supported / contradicted / insufficient_evidence + 证据字段。
P1-2 接口：check 返回 dict；提供 check_triple() 兼容旧三元组解包。
"""

import os
import re
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENCODER_NAME = str(Path(BASE_DIR) / "models" / "LaBSE")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SIM_SUPPORT_THRESHOLD = 0.55
SIM_LOW_THRESHOLD = 0.35  # 仅作为“语义很弱”标记，归 insufficient_evidence


class FactChecker:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME, local_files_only=True)
        self.model = AutoModel.from_pretrained(ENCODER_NAME, local_files_only=True).to(DEVICE)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        enc = self.tokenizer(texts, truncation=True, max_length=256, padding=True, return_tensors="pt").to(DEVICE)
        out = self.model(**enc)
        return out.last_hidden_state[:, 0, :]

    def _split_claims(self, answer):
        if not answer:
            return []
        parts = re.split(r"[。．.；;\n！!？?]+", answer)
        claims = [p.strip() for p in parts if len(p.strip()) >= 6]
        return claims if claims else [answer.strip()]

    def _low_sim_status(self):
        return "insufficient_evidence"

    def check(self, answer, reference_docs, ground_truth_doc_id=None):
        if not answer or not reference_docs:
            return {
                "status": "insufficient_evidence", "is_hallucination": True, "max_sim": 0.0,
                "evidence_doc_id": "", "evidence_snippet": "", "claim_results": [],
                "message": "无参考文档或答案为空，证据不足",
            }

        ref_ids = [d.get("doc_id") for d in reference_docs]
        if ground_truth_doc_id and ground_truth_doc_id not in ref_ids:
            ans_emb = self.encode([answer])
            ref_embs = self.encode([d.get("content", "") for d in reference_docs])
            ans_n = F.normalize(ans_emb, dim=-1); ref_n = F.normalize(ref_embs, dim=-1)
            sims = (ans_n @ ref_n.T).squeeze(0)
            max_sim = float(sims.max().item()) if sims.numel() else 0.0
            best_idx = int(sims.argmax().item()) if sims.numel() else 0
            return {
                "status": "insufficient_evidence", "is_hallucination": True, "max_sim": max_sim,
                "evidence_doc_id": reference_docs[best_idx].get("doc_id", ""),
                "evidence_snippet": reference_docs[best_idx].get("content", "")[:120],
                "claim_results": [],
                "message": f"正确参考文档 {ground_truth_doc_id} 未进入参考上下文，证据不足；最高相似度 {max_sim:.3f}",
            }

        claims = self._split_claims(answer)
        ref_texts = [d.get("content", "") for d in reference_docs]
        claim_embs = self.encode(claims)
        ref_embs = self.encode(ref_texts)
        sim_mat = F.normalize(claim_embs, dim=-1) @ F.normalize(ref_embs, dim=-1).T

        claim_results = []
        supported_cnt = 0
        max_sim_all = -1.0
        best_doc_idx = 0

        for i, claim in enumerate(claims):
            sims = sim_mat[i]
            if sims.numel() == 0:
                claim_results.append({"claim": claim, "status": "insufficient_evidence",
                                      "max_sim": 0.0, "evidence_doc_id": "", "evidence_snippet": ""})
                continue
            best_idx = int(sims.argmax().item())
            max_sim = float(sims.max().item())
            # 先比较并更新 best_doc_idx，再更新 max_sim_all
            if max_sim > max_sim_all:
                max_sim_all = max_sim
                best_doc_idx = best_idx

            if max_sim >= SIM_SUPPORT_THRESHOLD:
                c_status = "supported"
                supported_cnt += 1
            else:
                # 低相似度（含 <=0.35）均归 insufficient_evidence，不直接判矛盾
                c_status = "insufficient_evidence"

            claim_results.append({
                "claim": claim, "status": c_status, "max_sim": max_sim,
                "evidence_doc_id": reference_docs[best_idx].get("doc_id", ""),
                "evidence_snippet": ref_texts[best_idx][:120],
            })

        if supported_cnt == len(claims) and len(claims) > 0:
            status = "supported"
        else:
            status = "insufficient_evidence"
        is_hallucination = status != "supported"
        best_doc = reference_docs[best_doc_idx] if reference_docs else {}
        return {
            "status": status, "is_hallucination": is_hallucination,
            "max_sim": max(0.0, max_sim_all),
            "evidence_doc_id": best_doc.get("doc_id", ""),
            "evidence_snippet": best_doc.get("content", "")[:120],
            "claim_results": claim_results,
            "message": f"状态={status}；主张数={len(claims)}，支持={supported_cnt}；最高相似度={max(0.0, max_sim_all):.3f}",
        }

    def check_triple(self, answer, reference_docs, ground_truth_doc_id=None):
        """兼容旧三元组解包：(is_hallucination, max_sim, message)"""
        r = self.check(answer, reference_docs, ground_truth_doc_id=ground_truth_doc_id)
        return r["is_hallucination"], r["max_sim"], r["message"]


if __name__ == "__main__":
    fc = FactChecker()
    docs = [{"doc_id": "doc_001", "content": "蒙古国地处内陆温带大陆性气候带，传统畜牧业重要。"}]
    res = fc.check("蒙古国以畜牧业为主。", docs, ground_truth_doc_id="doc_001")
    print(res["status"], res["max_sim"], res["message"])