"""
成员 C／D 整合：统一口径的端到端消融实验。

三种配置使用同一测试查询集、同一 Top-15 候选池和同一 Top-5 生成上下文：
1. baseline：原始 Top-5 -> LLM 生成 -> 统一事实校验；
2. rerank_only：重排 Top-5 -> LLM 生成 -> 统一事实校验；
3. rerank_factcheck：证据不足时安全拒答；明确矛盾时才触发一次修正生成。

运行时决策只使用检索证据，不使用 ground_truth_doc_id；该标签仅用于最终评价。
安全拒答不计入事实幻觉，但计为未回答；同时报告 abstention_rate、coverage 和
selective_accuracy，避免把拒答与答错混为一谈。
"""

import csv
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "B"))
sys.path.insert(0, BASE_DIR)

from B.inference_api import InferenceAPI
from contrastive_reranker import RerankerInference, TEST_EPISODES_PATH, build_splits
from fact_check import FactChecker

KB_PATH = os.path.join(BASE_DIR, "knowledge_base.json")
OUT_CSV = os.path.join(BASE_DIR, "ablation_results.csv")
OUT_DETAILS = os.path.join(BASE_DIR, "ablation_details.csv")

TOP_K_POOL = 15
EVAL_TOP_K = 5
SAFE_ABSTENTION = "根据当前检索证据无法确定，因此不作事实性回答。"


def safe_unpack_api_result(res):
    if isinstance(res, tuple) and len(res) == 4:
        return res
    raise ValueError(f"Unexpected API return type: {type(res)}")


def rank_of_gt(docs, gt_id):
    for index, doc in enumerate(docs, start=1):
        if doc.get("doc_id") == gt_id:
            return index
    return None


def correction_query(question, previous_answer, check_result):
    """构造不依赖测试标签的修正指令；参考文档由调用方另行传入。"""
    return f"""请根据本次提供的参考文档修正上一版回答。
【原始问题】
{question}
【上一版回答】
{previous_answer}
【运行时校验提示】
{check_result.get("message", "证据不足")}
【修正要求】
只保留能够被参考文档支持的内容，删除无依据扩写和无关实体。
如果参考文档不足以回答，请明确说明“根据当前检索证据无法确定”，不要猜测。
"""


def evaluate_answer(checker, answer, docs, gt_id):
    """最终评价可以使用测试标签；该结果不参与运行时的修正决策。"""
    result = checker.check(answer, docs, ground_truth_doc_id=gt_id)
    return result, result.get("status") == "supported"


def base_detail(episode_id, config, gt_id, rank, docs, answer):
    return {
        "episode_id": episode_id,
        "config": config,
        "gt_doc_id": gt_id,
        "rank_of_gt": rank,
        "top1_doc_id": docs[0].get("doc_id", "") if docs else "",
        "rerank_top1_score": docs[0].get("rerank_score", "") if docs else "",
        "answer": answer,
        "initial_factcheck_status": "",
        "intervention_action": "none",
        "correction_triggered": 0,
        "abstained": 0,
        "factcheck_status": "",
        "factcheck_evidence": "",
        "factcheck_message": "",
    }


def run(shot="1shot"):
    if not os.path.exists(TEST_EPISODES_PATH):
        build_splits()
    with open(KB_PATH, "r", encoding="utf-8") as file:
        kb = json.load(file)
    # 保留知识库读取校验，确保文件存在且为合法 JSON；排名按 doc_id 精确计算。
    if not isinstance(kb, list) or not kb:
        raise ValueError("knowledge_base.json 必须是非空列表")
    with open(TEST_EPISODES_PATH, "r", encoding="utf-8") as file:
        episodes = json.load(file)["episodes"]

    api = InferenceAPI(kb_path=KB_PATH, top_k=TOP_K_POOL)
    # 复用 InferenceAPI 已加载的 LLM，避免 Qwen 被重复加载占用两倍内存。
    llm = api.llm
    reranker = RerankerInference(shot=shot)
    checker = FactChecker()

    rows = []
    detail_rows = []

    for episode in episodes:
        qid = episode.get("episode_query_id")
        question = episode.get("low_resource_question")
        zh_question = episode.get("zh_question", question)
        gt_id = episode.get("ground_truth_doc_id")

        _, retrieved, _, _ = safe_unpack_api_result(api.run(question))
        retrieved_top5 = retrieved[:EVAL_TOP_K]
        reranked_top5 = reranker.rerank(zh_question, retrieved)[:EVAL_TOP_K]

        # baseline 也显式使用原始 Top-5 重生成，避免沿用 API 的 Top-15 答案。
        baseline_answer, _ = llm.call_llm_with_context(question, retrieved_top5)
        rank_b = rank_of_gt(retrieved_top5, gt_id)
        fc_b, ok_b = evaluate_answer(checker, baseline_answer, retrieved_top5, gt_id)
        rows.append({
            "episode_id": qid,
            "config": "baseline",
            "top1": int(rank_b == 1),
            "recall@5": int(rank_b is not None and rank_b <= 5),
            "mrr": 1.0 / rank_b if rank_b else 0.0,
            "hallucination": int(not ok_b),
            "accuracy": int(ok_b),
            "correction_triggered": 0,
            "abstained": 0,
        })
        detail_b = base_detail(qid, "baseline", gt_id, rank_b, retrieved_top5, baseline_answer)
        detail_b.update({
            "factcheck_status": fc_b.get("status", ""),
            "factcheck_evidence": fc_b.get("evidence_doc_id", ""),
            "factcheck_message": fc_b.get("message", ""),
        })
        detail_rows.append(detail_b)

        # rerank_only：只重排并重生成，不执行修正。
        rerank_answer, _ = llm.call_llm_with_context(question, reranked_top5)
        rank_r = rank_of_gt(reranked_top5, gt_id)
        fc_r, ok_r = evaluate_answer(checker, rerank_answer, reranked_top5, gt_id)
        rows.append({
            "episode_id": qid,
            "config": "rerank_only",
            "top1": int(rank_r == 1),
            "recall@5": int(rank_r is not None and rank_r <= 5),
            "mrr": 1.0 / rank_r if rank_r else 0.0,
            "hallucination": int(not ok_r),
            "accuracy": int(ok_r),
            "correction_triggered": 0,
            "abstained": 0,
        })
        detail_r = base_detail(qid, "rerank_only", gt_id, rank_r, reranked_top5, rerank_answer)
        detail_r.update({
            "factcheck_status": fc_r.get("status", ""),
            "factcheck_evidence": fc_r.get("evidence_doc_id", ""),
            "factcheck_message": fc_r.get("message", ""),
        })
        detail_rows.append(detail_r)

        # 运行时校验不传入 gt_id，确保干预决策不使用测试答案。
        runtime_fc = checker.check(rerank_answer, reranked_top5)
        runtime_status = runtime_fc.get("status")
        correction_triggered = False
        abstained = False
        action = "none"
        final_answer = rerank_answer

        if runtime_status == "insufficient_evidence":
            # 没有足够证据时安全拒答，不再基于错误候选强行扩写。
            final_answer = SAFE_ABSTENTION
            abstained = True
            action = "abstain"
        elif runtime_status == "contradicted":
            # 只有明确矛盾才尝试一次修正；当前保守校验通常不会输出该状态。
            correction_triggered = True
            action = "correct"
            final_answer, _ = llm.call_llm_with_context(
                correction_query(question, rerank_answer, runtime_fc),
                reranked_top5,
            )

        fc_f, ok_f = evaluate_answer(checker, final_answer, reranked_top5, gt_id)
        rows.append({
            "episode_id": qid,
            "config": "rerank_factcheck",
            "top1": int(rank_r == 1),
            "recall@5": int(rank_r is not None and rank_r <= 5),
            "mrr": 1.0 / rank_r if rank_r else 0.0,
            # 安全拒答不产生事实性错误，但也不计为正确回答。
            "hallucination": int(not ok_f and not abstained),
            "accuracy": int(ok_f),
            "correction_triggered": int(correction_triggered),
            "abstained": int(abstained),
        })
        detail_f = base_detail(
            qid, "rerank_factcheck", gt_id, rank_r, reranked_top5, final_answer
        )
        detail_f.update({
            "initial_factcheck_status": runtime_status or "",
            "intervention_action": action,
            "correction_triggered": int(correction_triggered),
            "abstained": int(abstained),
            "factcheck_status": fc_f.get("status", ""),
            "factcheck_evidence": fc_f.get("evidence_doc_id", ""),
            "factcheck_message": fc_f.get("message", ""),
        })
        detail_rows.append(detail_f)

    configs = ["baseline", "rerank_only", "rerank_factcheck"]
    summary = {}
    for config in configs:
        config_rows = [row for row in rows if row["config"] == config]
        n = max(1, len(config_rows))
        answered = sum(1 - row["abstained"] for row in config_rows)
        supported = sum(row["accuracy"] for row in config_rows)
        summary[config] = {
            "top1": sum(row["top1"] for row in config_rows) / n,
            "recall@5": sum(row["recall@5"] for row in config_rows) / n,
            "mrr": sum(row["mrr"] for row in config_rows) / n,
            "hallucination_rate": sum(row["hallucination"] for row in config_rows) / n,
            "accuracy": supported / n,
            "correction_rate": sum(row["correction_triggered"] for row in config_rows) / n,
            "abstention_rate": sum(row["abstained"] for row in config_rows) / n,
            "coverage": answered / n,
            "selective_accuracy": supported / answered if answered else 0.0,
        }

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "config", "top1", "recall@5", "mrr", "hallucination_rate",
            "accuracy", "correction_rate", "abstention_rate", "coverage",
            "selective_accuracy",
        ])
        for config in configs:
            metrics = summary[config]
            writer.writerow([
                config,
                f"{metrics['top1']:.4f}",
                f"{metrics['recall@5']:.4f}",
                f"{metrics['mrr']:.4f}",
                f"{metrics['hallucination_rate']:.4f}",
                f"{metrics['accuracy']:.4f}",
                f"{metrics['correction_rate']:.4f}",
                f"{metrics['abstention_rate']:.4f}",
                f"{metrics['coverage']:.4f}",
                f"{metrics['selective_accuracy']:.4f}",
            ])

    detail_fields = [
        "episode_id", "config", "gt_doc_id", "rank_of_gt", "top1_doc_id",
        "rerank_top1_score", "answer", "initial_factcheck_status",
        "intervention_action", "correction_triggered", "abstained",
        "factcheck_status", "factcheck_evidence", "factcheck_message",
    ]
    with open(OUT_DETAILS, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    print("[C/D] Ablation saved:", OUT_CSV, OUT_DETAILS)
    for config in configs:
        metrics = summary[config]
        print(
            f"  {config}: top1={metrics['top1']:.3f}, "
            f"r@5={metrics['recall@5']:.3f}, mrr={metrics['mrr']:.3f}, "
            f"halluc={metrics['hallucination_rate']:.3f}, "
            f"acc={metrics['accuracy']:.3f}, "
            f"correction={metrics['correction_rate']:.3f}, "
            f"abstain={metrics['abstention_rate']:.3f}, "
            f"coverage={metrics['coverage']:.3f}, "
            f"selective_acc={metrics['selective_accuracy']:.3f}"
        )
    return summary


if __name__ == "__main__":
    run(shot="1shot")
