#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成员 D：低资源语言 RAG 统一评测入口（新版 C 接口适配）。

默认只评测 splits/test_episodes.json 的独立测试集，候选池 Top-15，两种 RAG
均使用 Top-5 重新生成。可用 --shots 1 5 分别加载对应重排器权重。
--eval-split all 包含训练查询，只能用于诊断，不能作为最终独立测试结论。

指标口径：
1. retrieval_recall_at_k / top1_topic_accuracy：评价重排前后检索结果；
2. answer_accuracy / hallucination_rate：使用新版 FactChecker 做自动主张支持
   代理评价；RAG 额外要求正确文档进入实际生成上下文，避免 q00 类误判；
3. ground_truth_context_coverage：正确文档进入生成上下文的比例；原生 LLM 为空。

新版 C 文件放在项目根目录：contrastive_reranker.py、fact_check.py。
权重默认：reranker_1shot.pt、reranker_5shot.pt。

示例：
    python evaluate.py --data-dir A/data --shots 1 5 --num-episodes 0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

METHODS = ("native_llm", "standard_rag", "contrastive_rag")
PROJECT_ROOT = Path(__file__).resolve().parent


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def mean_or_none(values: Iterable[Any]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def format_metric(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def is_simulated_answer(answer: str) -> bool:
    """识别 B 模块 fallback 文本，防止模拟结果被误报为真实模型实验。"""
    normalized = answer.upper().replace("‑", "-").replace("–", "-")
    return (
        normalized.startswith("[")
        and "SIM" in normalized
        and ("ANSWER" in normalized or "BASELINE" in normalized)
    )


def validate_inputs(kb: Any, episodes_data: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(kb, list) or not kb:
        raise ValueError("knowledge_base.json 必须是非空文档列表。")
    if not isinstance(episodes_data, dict):
        raise ValueError("episodes.json 顶层必须是字典。")

    kb_map: dict[str, dict[str, Any]] = {}
    for doc in kb:
        doc_id = doc.get("doc_id")
        if not doc_id:
            raise ValueError("知识库存在缺少 doc_id 的文档。")
        if doc_id in kb_map:
            raise ValueError(f"知识库 doc_id 重复：{doc_id}")
        kb_map[doc_id] = doc
    return kb_map


def select_episodes(
    episodes_data: dict[str, Any],
    shot: int,
    requested: int,
    strict: bool,
    kb_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    key = f"{shot}_shot_episodes"
    episodes = episodes_data.get(key)
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"episodes.json 中不存在非空列表 {key}。")

    if requested > 0 and len(episodes) < requested:
        message = (
            f"{key} 仅有 {len(episodes)} 个 episodes，无法取得请求的 {requested} 个。"
        )
        if strict:
            raise ValueError(message + " 请由成员 A 补充数据，勿重复采样冒充新 episode。")
        print(f"[警告] {message} 本次使用全部 {len(episodes)} 个。")
    selected = episodes[:requested] if requested > 0 else episodes

    required = {"episode_query_id", "low_resource_question", "ground_truth_doc_id"}
    for episode in selected:
        missing = required - set(episode)
        if missing:
            raise ValueError(f"episode 缺少字段 {sorted(missing)}：{episode}")
        gt_id = episode["ground_truth_doc_id"]
        if gt_id not in kb_map:
            raise ValueError(f"episode {episode['episode_query_id']} 的正确文档 {gt_id} 不在知识库中。")
    return selected


class Evaluator:
    """只负责串联既有模块，不重新实现编码器、重排器或生成模型。"""

    def __init__(
        self,
        api: Any,
        checker: Any,
        kb_map: dict[str, dict[str, Any]],
        top_k: int,
        rerankers: dict[int, Any] | None = None,
        generation_top_k: int = 5,
        pool_k: int = 15,
    ) -> None:
        self.api = api
        self.checker = checker
        self.rerankers = rerankers or {}
        self.kb_map = kb_map
        self.top_k = top_k
        self.pool_k = pool_k
        self.generation_top_k = generation_top_k

    def _answer_metrics(
        self,
        answer: str,
        episode: dict[str, Any],
        context_docs: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """返回新版 FactChecker 指标，并对 RAG 增加真实生成证据门槛。

        所有方案都用正确参考文本评价答案主张；RAG 额外要求正确文档确实进入
        本次生成上下文。原生 LLM 没有检索上下文，只评价答案本身。
        """
        gt_id = episode["ground_truth_doc_id"]
        gt_doc = self.kb_map[gt_id]
        explicit_answer = episode.get("reference_answer") or episode.get("ground_truth_answer")
        reference = explicit_answer or gt_doc.get("content", "")
        reference_source = "reference_answer" if explicit_answer else "ground_truth_doc"
        if not reference:
            raise ValueError(f"{gt_id} 没有可用于答案评测的参考文本。")

        reference_result = self.checker.check(
            answer,
            [{"doc_id": gt_id, "content": reference}],
            ground_truth_doc_id=gt_id,
        )
        if not isinstance(reference_result, dict):
            raise TypeError("新版 FactChecker.check 必须返回 dict，请使用 C 二次修改后的 fact_check.py")
        reference_supported = reference_result.get("status") == "supported"

        # 原生 LLM 没有检索证据门槛；RAG 必须让正确文档进入实际生成上下文。
        ground_truth_in_context = None
        context_result = None
        if context_docs is not None:
            ground_truth_in_context = int(
                any(doc.get("doc_id") == gt_id for doc in context_docs)
            )
            context_result = self.checker.check(
                answer, context_docs, ground_truth_doc_id=gt_id
            )
            if not isinstance(context_result, dict):
                raise TypeError("FactChecker.check 返回值格式错误")

        evidence_ok = ground_truth_in_context != 0
        accuracy = int(reference_supported and evidence_ok and bool(answer.strip()))
        hallucination = int(not accuracy)
        if accuracy:
            final_status = "supported"
        elif not reference_supported:
            final_status = reference_result.get("status", "insufficient_evidence")
        else:
            final_status = "insufficient_evidence"

        mode = f"{reference_source}_claim_proxy"
        if context_docs is not None:
            mode += "+ground_truth_context_required"
        messages = [f"参考校验：{reference_result.get('message', '')}"]
        if context_result is not None:
            messages.append(f"上下文校验：{context_result.get('message', '')}")
        evidence_source = context_result or reference_result
        return {
            "answer_accuracy": accuracy,
            "hallucination": hallucination,
            "answer_similarity": f"{float(reference_result.get('max_sim', 0.0)):.6f}",
            "metric_mode": mode,
            "fact_check_status": final_status,
            "reference_factcheck_status": reference_result.get("status", ""),
            "context_factcheck_status": (
                context_result.get("status", "") if context_result is not None else ""
            ),
            "ground_truth_in_context": ground_truth_in_context,
            "fact_check_message": "；".join(messages),
            "evidence_doc_id": evidence_source.get("evidence_doc_id", ""),
            "evidence_snippet": evidence_source.get("evidence_snippet", ""),
        }

    def _base_row(self, episode: dict[str, Any], shot: int, method: str) -> dict[str, Any]:
        gt_doc = self.kb_map[episode["ground_truth_doc_id"]]
        return {
            "shot": shot,
            "episode_id": episode["episode_query_id"],
            "method": method,
            "question": episode["low_resource_question"],
            "zh_question": episode.get("zh_question", ""),
            "ground_truth_doc_id": episode["ground_truth_doc_id"],
            "ground_truth_topic": gt_doc.get("topic", ""),
            "support_doc_ids": "|".join(
                str(doc.get("doc_id", "")) for doc in episode.get("support_set", [])
            ),
        }

    def _finish_row(
        self,
        row: dict[str, Any],
        episode: dict[str, Any],
        docs: list[dict[str, Any]] | None,
        answer: str,
        confidence: float,
        context_docs: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        row.update(self._answer_metrics(answer, episode, context_docs))
        row.update(
            {
                "answer": answer,
                "confidence": confidence,
                "is_simulated_answer": int(is_simulated_answer(answer)),
            }
        )

        if docs is None:  # 原生 LLM 没有检索阶段，检索指标保持为空。
            row.update(
                {
                    "retrieved_doc_ids": "",
                    "top1_doc_id": "",
                    "top1_topic": "",
                    "retrieval_hit_at_k": None,
                    "top1_topic_correct": None,
                    "retrieval_hallucination_proxy": None,
                }
            )
            return row

        docs = docs[: self.top_k]
        doc_ids = [str(doc.get("doc_id", "")) for doc in docs]
        gt_id = episode["ground_truth_doc_id"]
        top1 = docs[0] if docs else {}
        top1_id = str(top1.get("doc_id", ""))
        top1_doc = self.kb_map.get(top1_id, top1)
        top1_topic = top1.get("topic", "") or top1_doc.get("topic", "")
        top1_correct = int(bool(docs) and top1_topic == row["ground_truth_topic"])
        row.update(
            {
                "retrieved_doc_ids": "|".join(doc_ids),
                "top1_doc_id": top1_id,
                "top1_topic": top1_topic,
                "retrieval_hit_at_k": int(gt_id in doc_ids),
                "top1_topic_correct": top1_correct,
                "retrieval_hallucination_proxy": int(not top1_correct),
            }
        )
        return row

    def evaluate_episode(
        self, episode: dict[str, Any], shot: int, methods: Iterable[str]
    ) -> list[dict[str, Any]]:
        methods = list(methods)
        question = episode["low_resource_question"]
        zh_question = episode.get("zh_question", question)
        rows: list[dict[str, Any]] = []

        # 两种 RAG 共用同一次 Top-15 检索；答案均由 D 用 Top-5 上下文生成，
        # 避免 B 的 api.run 额外生成 Top-15 答案造成口径不一致和重复耗时。
        retrieved_docs: list[dict[str, Any]] | None = None
        if any(method in methods for method in ("standard_rag", "contrastive_rag")):
            retrieved_docs = self.api.rag.retrieve(question, top_k=self.pool_k)

        for method in methods:
            row = self._base_row(episode, shot, method)
            if method == "native_llm":
                answer, confidence = self.api.llm.call_llm_raw(question)
                rows.append(self._finish_row(row, episode, None, answer, float(confidence), None))
                continue

            assert retrieved_docs is not None
            retrieved = retrieved_docs
            if method == "standard_rag":
                generation_docs = retrieved[: self.generation_top_k]
                rag_answer, rag_confidence = self.api.llm.call_llm_with_context(
                    question, generation_docs
                )
                rows.append(
                    self._finish_row(
                        row, episode, retrieved, rag_answer, float(rag_confidence), generation_docs
                    )
                )
                continue

            if method == "contrastive_rag":
                reranker = self.rerankers.get(shot)
                if reranker is None:
                    raise RuntimeError(f"缺少 {shot}-shot 对应的 RerankerInference。")
                # C 当前以中文问题训练/推理，因此沿用其 zh_question 接口约定。
                reranked = reranker.rerank(zh_question, [dict(doc) for doc in retrieved])
                # 必须基于重排后的 Top-5 重新生成，不能复用标准 RAG 的旧答案。
                generation_docs = reranked[: self.generation_top_k]
                answer, confidence = self.api.llm.call_llm_with_context(
                    question, generation_docs
                )
                # 召回率在重排后的 Top-K 上计算，生成截断不影响检索口径。
                rows.append(
                    self._finish_row(
                        row, episode, reranked, answer, float(confidence), generation_docs
                    )
                )
                continue

            raise ValueError(f"未知评测方法：{method}")
        return rows


DETAIL_FIELDS = [
    "shot",
    "episode_id",
    "method",
    "question",
    "zh_question",
    "ground_truth_doc_id",
    "ground_truth_topic",
    "support_doc_ids",
    "retrieved_doc_ids",
    "top1_doc_id",
    "top1_topic",
    "retrieval_hit_at_k",
    "top1_topic_correct",
    "retrieval_hallucination_proxy",
    "answer",
    "confidence",
    "answer_accuracy",
    "hallucination",
    "answer_similarity",
    "metric_mode",
    "fact_check_status",
    "reference_factcheck_status",
    "context_factcheck_status",
    "ground_truth_in_context",
    "evidence_doc_id",
    "evidence_snippet",
    "fact_check_message",
    "is_simulated_answer",
]


def summarize(rows: list[dict[str, Any]], top_k: int, pool_k: int) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(int(row["shot"]), str(row["method"]))].append(row)

    summary: list[dict[str, Any]] = []
    for (shot, method), group in sorted(groups.items()):
        modes = sorted({str(row["metric_mode"]) for row in group})
        retrieval_values = [row["retrieval_hit_at_k"] for row in group if row["retrieval_hit_at_k"] is not None]
        answer_values = [row["answer_accuracy"] for row in group if row["answer_accuracy"] is not None]
        summary.append(
            {
                "shot": shot,
                "method": method,
                "num_episodes": len(group),
                "num_answer_evaluated": len(answer_values),
                "num_retrieval_evaluated": len(retrieval_values),
                "candidate_pool_k": pool_k if retrieval_values else None,
                "metric_mode": "+".join(modes),
                "hallucination_rate": format_metric(mean_or_none(row["hallucination"] for row in group)),
                "answer_accuracy": format_metric(mean_or_none(answer_values)),
                f"retrieval_recall_at_{top_k}": format_metric(mean_or_none(retrieval_values)),
                "top1_topic_accuracy": format_metric(
                    mean_or_none(row["top1_topic_correct"] for row in group)
                ),
                "ground_truth_context_coverage": format_metric(
                    mean_or_none(row["ground_truth_in_context"] for row in group)
                ),
                "simulated_answer_rate": format_metric(
                    mean_or_none(row["is_simulated_answer"] for row in group)
                ),
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_runtime(args: argparse.Namespace) -> tuple[Any, dict[int, Any], Any]:
    """加载 B 与根目录中的新版 C 模块，并按 shot 加载独立权重。"""
    b_dir = PROJECT_ROOT / "B"
    if not b_dir.is_dir():
        raise FileNotFoundError(f"未找到成员 B 目录：{b_dir}")
    baseline_source = (b_dir / "baseline_rag.py").read_text(encoding="utf-8")
    if 'encoding="utf‑8"' in baseline_source or "encoding='utf‑8'" in baseline_source:
        raise RuntimeError(
            "成员 B 的 B/baseline_rag.py 第 19 行把 encoding=\"utf-8\" 中的连字符写成了 "
            "Unicode 字符“‑”。请改为 encoding=\"utf-8\" 后再运行；否则 Python 无法读取知识库。"
        )
    if not args.encoder_path.is_dir():
        raise FileNotFoundError(
            f"未找到本地 LaBSE：{args.encoder_path}\n"
            "请将模型放到 models/LaBSE，或通过 --encoder-path 指定实际目录。"
        )
    if not (PROJECT_ROOT / "fact_check.py").is_file():
        raise FileNotFoundError("请将 C 二次修改中的 fact_check.py 放到项目根目录。")

    sys.path.insert(0, str(b_dir))
    import baseline_rag
    import dual_encoder
    import inference_api

    original_dual_encoder = dual_encoder.DualEncoder

    def configured_dual_encoder(*constructor_args: Any, **kwargs: Any) -> Any:
        kwargs["model_name"] = str(args.encoder_path)
        return original_dual_encoder(*constructor_args, **kwargs)

    inference_api.DualEncoder = configured_dual_encoder
    baseline_rag.DualEncoder = configured_dual_encoder
    api = inference_api.InferenceAPI(
        kb_path=str(args.knowledge_base), top_k=args.pool_k
    )

    # 新版 C 文件按 README 约定放在项目根目录，而不是 C/ 子目录。
    sys.path.insert(0, str(PROJECT_ROOT))
    import fact_check

    fact_check.ENCODER_NAME = str(args.encoder_path)
    if hasattr(fact_check, "SIM_SUPPORT_THRESHOLD"):
        fact_check.SIM_SUPPORT_THRESHOLD = args.similarity_threshold
    else:
        raise RuntimeError("当前 fact_check.py 不是 C 二次修改后的版本。")
    checker = fact_check.FactChecker()

    rerankers: dict[int, Any] = {}
    if "contrastive_rag" in args.methods:
        if not (PROJECT_ROOT / "contrastive_reranker.py").is_file():
            raise FileNotFoundError("请将第一步修正后的 contrastive_reranker.py 放到项目根目录。")
        import contrastive_reranker

        contrastive_reranker.KB_PATH = str(args.knowledge_base)
        contrastive_reranker.TRAPS_PATH = str(args.traps)
        contrastive_reranker.EPISODES_PATH = str(args.episodes)
        contrastive_reranker.ENCODER_NAME = str(args.encoder_path)
        contrastive_reranker.RERANKER_1SHOT = str(args.reranker_1shot_path)
        contrastive_reranker.RERANKER_5SHOT = str(args.reranker_5shot_path)

        # 类定义时的 encoder_name 默认值仍指向旧路径，需要包装注入。
        original_contrastive_reranker = contrastive_reranker.ContrastiveReranker

        def configured_contrastive_reranker(*constructor_args: Any, **kwargs: Any) -> Any:
            kwargs["encoder_name"] = str(args.encoder_path)
            return original_contrastive_reranker(*constructor_args, **kwargs)

        contrastive_reranker.ContrastiveReranker = configured_contrastive_reranker
        for shot in sorted(set(args.shots)):
            weight_path = (
                args.reranker_1shot_path if shot == 1 else args.reranker_5shot_path
            )
            rerankers[shot] = contrastive_reranker.RerankerInference(
                model_path=str(weight_path),
                shot=f"{shot}shot",
                auto_train_if_missing=False,
            )

    return api, rerankers, checker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="成员 D 统一评测：原生 LLM vs 标准 RAG vs 对比式 RAG"
    )
    parser.add_argument("--data-dir", default=".", help="A 模块 JSON 所在目录，默认项目根目录")
    parser.add_argument("--episodes", default=None, help="episodes.json 路径，优先于 --data-dir")
    parser.add_argument("--knowledge-base", default=None, help="knowledge_base.json 路径")
    parser.add_argument("--traps", default=None, help="traps.json 路径")
    parser.add_argument("--encoder-path", default="models/LaBSE", help="本地 LaBSE 目录")
    parser.add_argument("--reranker-1shot-path", default="reranker_1shot.pt", help="1-shot 重排器权重")
    parser.add_argument("--reranker-5shot-path", default="reranker_5shot.pt", help="5-shot 重排器权重")
    parser.add_argument("--output-dir", default="results", help="评测 CSV 输出目录")
    parser.add_argument(
        "--eval-split",
        choices=("test", "all"),
        default="test",
        help="默认仅评测 C 的独立 test；all 含训练查询，只能用于诊断",
    )
    parser.add_argument("--pool-k", type=int, default=15, help="原始候选池大小，默认 15")
    parser.add_argument("--shots", type=int, nargs="+", choices=(1, 5), default=[1])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=50,
        help="每种 shot 请求的 episode 数；0 表示全部，默认 50",
    )
    parser.add_argument(
        "--strict-num-episodes",
        action="store_true",
        help="数据不足 --num-episodes 时直接报错，而不是使用现有全部数据",
    )
    parser.add_argument("--top-k", type=int, default=5, help="检索与召回率截断，默认 5")
    parser.add_argument(
        "--generation-top-k",
        type=int,
        default=5,
        help="两种 RAG 重排后送入生成器的文档数，默认 5",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.55,
        help="答案与正确参考文档的语义一致性阈值，默认沿用 C 的 0.55",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.num_episodes < 0:
        raise ValueError("--num-episodes 不能小于 0。")
    if args.top_k <= 0 or args.generation_top_k <= 0 or args.pool_k <= 0:
        raise ValueError("--top-k、--generation-top-k 与 --pool-k 必须大于 0。")
    if args.top_k > args.pool_k or args.generation_top_k > args.pool_k:
        raise ValueError("Top-K 与生成上下文数量不能超过候选池 --pool-k。")
    if not -1.0 <= args.similarity_threshold <= 1.0:
        raise ValueError("--similarity-threshold 应位于 [-1, 1]。")
    if "contrastive_rag" in args.methods:
        for shot in sorted(set(args.shots)):
            weight_path = (
                args.reranker_1shot_path if shot == 1 else args.reranker_5shot_path
            )
            if not weight_path.is_file():
                raise FileNotFoundError(
                    f"缺少 {shot}-shot 权重：{weight_path}\n"
                    "请先运行修正后的 contrastive_reranker.py 生成两套权重。"
                )
    if args.eval_split == "all" and "contrastive_rag" in args.methods:
        print("[警告] all 包含训练查询，只能用于诊断，不能作为独立测试结论。")


def print_summary(summary: list[dict[str, Any]], top_k: int) -> None:
    recall_key = f"retrieval_recall_at_{top_k}"
    print("\n========== 统一评测汇总 ==========")
    for row in summary:
        recall = row[recall_key] or "N/A"
        print(
            f"{row['shot']}-shot | {row['method']:16s} | n={row['num_episodes']:>2} | "
            f"幻觉率={row['hallucination_rate']} | 准确率={row['answer_accuracy']} | "
            f"Recall@{top_k}={recall} | 模拟答案占比={row['simulated_answer_rate']}"
        )
    print("注意：答案指标为自动主张支持代理；RAG 还要求正确文档进入实际生成上下文，均不等同于人工事实标注。")
    if any(float(row["simulated_answer_rate"] or 0) > 0 for row in summary):
        print("警告：检测到 B 模块 fallback 模拟答案，相关结果只能用于流程联调，不能作为真实模型实验结论。")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    data_dir = resolve_path(args.data_dir)
    args.episodes = resolve_path(args.episodes) if args.episodes else data_dir / "episodes.json"
    args.knowledge_base = (
        resolve_path(args.knowledge_base) if args.knowledge_base else data_dir / "knowledge_base.json"
    )
    args.traps = resolve_path(args.traps) if args.traps else data_dir / "traps.json"
    args.encoder_path = resolve_path(args.encoder_path)
    args.reranker_1shot_path = resolve_path(args.reranker_1shot_path)
    args.reranker_5shot_path = resolve_path(args.reranker_5shot_path)
    args.output_dir = resolve_path(args.output_dir)
    validate_args(args)

    episodes_data = load_json(args.episodes)
    kb_map = validate_inputs(load_json(args.knowledge_base), episodes_data)
    seed = episodes_data.get("seed")
    if seed != 42:
        print(f"[警告] episodes.json 的 seed={seed!r}，与全组约定 seed=42 不一致。")

    # 默认只使用 C 的独立 test；all 仅用于诊断，避免训练查询进入最终主实验。
    if args.eval_split == "test":
        test_split_path = PROJECT_ROOT / "splits" / "test_episodes.json"
        if not test_split_path.is_file():
            raise FileNotFoundError(
                f"缺少独立测试划分：{test_split_path}\n"
                "请先运行修正后的 contrastive_reranker.py 生成 splits。"
            )
        test_data = load_json(test_split_path)
        test_episodes = test_data.get("episodes", [])
        selected_by_shot = {}
        for shot in args.shots:
            adjusted = []
            for original_episode in test_episodes:
                episode = dict(original_episode)
                if shot == 5:
                    support_5shot = episode.get("support_set_5shot")
                    if not support_5shot:
                        raise ValueError(
                            "test_episodes.json 缺少 support_set_5shot；"
                            "请使用第一步修正后的 contrastive_reranker.py 重新生成 splits"
                        )
                    episode["support_set"] = support_5shot
                adjusted.append(episode)
            selected_by_shot[shot] = select_episodes(
                {f"{shot}_shot_episodes": adjusted},
                shot,
                args.num_episodes,
                args.strict_num_episodes,
                kb_map,
            )
    else:
        selected_by_shot = {
            shot: select_episodes(
                episodes_data,
                shot,
                args.num_episodes,
                args.strict_num_episodes,
                kb_map,
            )
            for shot in args.shots
        }

    api, rerankers, checker = load_runtime(args)
    evaluator = Evaluator(
        api=api,
        checker=checker,
        rerankers=rerankers,
        kb_map=kb_map,
        top_k=args.top_k,
        generation_top_k=args.generation_top_k,
        pool_k=args.pool_k,
    )

    detail_rows: list[dict[str, Any]] = []
    for shot, episodes in selected_by_shot.items():
        total = len(episodes)
        for index, episode in enumerate(episodes, start=1):
            detail_rows.extend(evaluator.evaluate_episode(episode, shot, args.methods))
            print(f"\r[评测进度] {shot}-shot: {index}/{total}", end="", flush=True)
        print()

    summary_rows = summarize(detail_rows, args.top_k, args.pool_k)
    summary_fields = [
        "shot",
        "method",
        "num_episodes",
        "num_answer_evaluated",
        "num_retrieval_evaluated",
        "candidate_pool_k",
        "metric_mode",
        "hallucination_rate",
        "answer_accuracy",
        f"retrieval_recall_at_{args.top_k}",
        "top1_topic_accuracy",
        "ground_truth_context_coverage",
        "simulated_answer_rate",
    ]
    detail_path = args.output_dir / "evaluation_details.csv"
    summary_path = args.output_dir / "evaluation_summary.csv"
    write_csv(detail_path, detail_rows, DETAIL_FIELDS)
    write_csv(summary_path, summary_rows, summary_fields)
    print_summary(summary_rows, args.top_k)
    print(f"\n逐条结果：{detail_path}")
    print(f"汇总结果：{summary_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"\n[评测终止] {error}", file=sys.stderr)
        raise SystemExit(2) from error
