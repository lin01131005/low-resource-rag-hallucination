#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""低资源语言对比式 RAG Gradio Demo。

放置于项目根目录，与 B/、models/、contrastive_reranker.py、fact_check.py 同级。
模型启动时加载一次；运行时事实校验不读取 ground_truth_doc_id。

安装与运行：
    python -m pip install gradio
    python demo_gradio.py --data-dir A/data
浏览器默认地址：http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent
SAFE_ABSTENTION = "根据当前检索证据无法确定，因此不作事实性回答。"
POOL_K = 15
GENERATION_TOP_K = 5


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def correction_query(question: str, previous_answer: str, check_result: dict[str, Any]) -> str:
    return f"""请根据本次提供的参考文档修正上一版回答。
【原始问题】
{question}
【上一版回答】
{previous_answer}
【校验提示】
{check_result.get("message", "检测到事实冲突")}
【修正要求】
只保留能够被参考文档支持的内容，删除无依据扩写和无关实体。
如果参考文档不足，请回答“根据当前检索证据无法确定”，不要猜测。
"""


class DemoRuntime:
    """全组模型的唯一运行时容器，避免每次点击都重新加载。"""

    def __init__(self, args: argparse.Namespace) -> None:
        data_dir = resolve_path(args.data_dir)
        self.kb_path = data_dir / "knowledge_base.json"
        episodes_path = data_dir / "episodes.json"
        encoder_path = resolve_path(args.encoder_path)
        weight_paths = {
            1: resolve_path(args.reranker_1shot_path),
            5: resolve_path(args.reranker_5shot_path),
        }
        for path in [self.kb_path, episodes_path, encoder_path, *weight_paths.values()]:
            if not path.exists():
                raise FileNotFoundError(f"缺少运行文件：{path}")

        sys.path.insert(0, str(PROJECT_ROOT / "B"))
        import baseline_rag
        import dual_encoder
        import B.inference_api as inference_api
        import contrastive_reranker
        import fact_check

        original_dual_encoder = dual_encoder.DualEncoder

        def configured_dual_encoder(*constructor_args: Any, **kwargs: Any) -> Any:
            kwargs["model_name"] = str(encoder_path)
            return original_dual_encoder(*constructor_args, **kwargs)

        inference_api.DualEncoder = configured_dual_encoder
        baseline_rag.DualEncoder = configured_dual_encoder
        contrastive_reranker.ENCODER_NAME = str(encoder_path)
        contrastive_reranker.KB_PATH = str(self.kb_path)
        fact_check.ENCODER_NAME = str(encoder_path)

        print("[Demo] 正在加载 B 模块与真实 LLM……")
        self.api = inference_api.InferenceAPI(kb_path=str(self.kb_path), top_k=POOL_K)
        self.checker = fact_check.FactChecker()
        self.rerankers = {}

        original_reranker = contrastive_reranker.ContrastiveReranker

        def configured_reranker(*constructor_args: Any, **kwargs: Any) -> Any:
            kwargs["encoder_name"] = str(encoder_path)
            return original_reranker(*constructor_args, **kwargs)

        contrastive_reranker.ContrastiveReranker = configured_reranker
        for shot, weight_path in weight_paths.items():
            print(f"[Demo] 正在加载 {shot}-shot 重排器：{weight_path}")
            self.rerankers[shot] = contrastive_reranker.RerankerInference(
                model_path=str(weight_path),
                shot=f"{shot}shot",
                auto_train_if_missing=False,
            )

        kb = load_json(self.kb_path)
        self.kb_map = {doc["doc_id"]: doc for doc in kb}
        episodes = load_json(episodes_path)
        self.question_map = {}
        for key in ("1_shot_episodes", "5_shot_episodes"):
            for episode in episodes.get(key, []):
                low_question = episode.get("low_resource_question", "").strip()
                zh_question = episode.get("zh_question", "").strip()
                if low_question and zh_question:
                    self.question_map[low_question] = zh_question
        # 示例只提供输入，不在运行时向事实校验暴露正确文档标签。
        self.examples = list(dict.fromkeys(self.question_map.keys()))[:4]
        if getattr(self.api.llm, "use_fallback", False):
            print("[Demo] [警告] 当前 LLM 为模拟 fallback，输出不能用于真实模型实验或正式演示。")
        print("[Demo] 全部模型加载完成。")


def document_rows(runtime: DemoRuntime, docs: list[dict[str, Any]]) -> list[list[Any]]:
    rows = []
    for index, doc in enumerate(docs, start=1):
        doc_id = str(doc.get("doc_id", ""))
        kb_doc = runtime.kb_map.get(doc_id, {})
        content = str(doc.get("content", "") or kb_doc.get("content", ""))
        content = " ".join(content.split())
        rows.append([
            int(doc.get("rerank_rank", index)),
            int(doc.get("orig_rank", index - 1)) + 1,
            doc_id,
            doc.get("topic", "") or kb_doc.get("topic", ""),
            f"{float(doc.get('score', 0.0)):.4f}",
            f"{float(doc.get('rerank_score', 0.0)):.4f}",
            "是" if doc.get("is_trap", kb_doc.get("is_trap", False)) else "否",
            content[:110] + ("……" if len(content) > 110 else ""),
        ])
    return rows


def verification_markdown(
    runtime_result: dict[str, Any],
    final_result: dict[str, Any],
    action: str,
) -> str:
    status_names = {
        "supported": "证据支持",
        "contradicted": "检测到矛盾",
        "insufficient_evidence": "证据不足",
    }
    action_names = {
        "none": "无需干预",
        "abstain": "已安全拒答",
        "correct": "已执行一次修正生成",
    }
    runtime_status = runtime_result.get("status", "insufficient_evidence")
    final_status = final_result.get("status", runtime_status)
    claims = runtime_result.get("claim_results", [])
    supported = sum(claim.get("status") == "supported" for claim in claims)
    lines = [
        f"**运行时校验：** {status_names.get(runtime_status, runtime_status)}",
        f"**最终状态：** {status_names.get(final_status, final_status)}",
        f"**系统动作：** {action_names.get(action, action)}",
        f"**主张检查：** 共 {len(claims)} 条，其中 {supported} 条达到支持阈值",
        f"**校验说明：** {final_result.get('message', runtime_result.get('message', ''))}",
    ]
    evidence_id = final_result.get("evidence_doc_id", "")
    evidence = final_result.get("evidence_snippet", "")
    if evidence_id or evidence:
        lines.extend([
            f"**证据文档：** `{evidence_id or '未指定'}`",
            f"**证据片段：** {evidence or '无'}",
        ])
    return "\n\n".join(lines)


def run_pipeline(runtime: DemoRuntime, question: str, shot: str) -> dict[str, Any]:
    question = question.strip()
    if not question:
        raise ValueError("请输入问题后再提交。")
    shot_key = 1 if str(shot).startswith("1") else 5

    retrieved = runtime.api.rag.retrieve(question, top_k=POOL_K)
    if not retrieved:
        empty = {"status": "insufficient_evidence", "message": "未检索到任何候选文档", "claim_results": []}
        return {
            "answer": SAFE_ABSTENTION,
            "draft": "",
            "verification": verification_markdown(empty, empty, "abstain"),
            "documents": [],
            "summary": (
                ("**运行警告：当前为模拟 fallback，输出不是真实 Qwen 结果。**\n\n" if getattr(runtime.api.llm, "use_fallback", False) else "")
                + "**检索结果：** 候选池为空，系统直接安全拒答。"
            ),
        }

    rerank_query = runtime.question_map.get(question, question)
    reranked = runtime.rerankers[shot_key].rerank(rerank_query, retrieved)
    generation_docs = reranked[:GENERATION_TOP_K]
    draft, confidence = runtime.api.llm.call_llm_with_context(question, generation_docs)

    # 运行时决策不读取测试标签；示例的中文对齐只用于重排查询。
    runtime_check = runtime.checker.check(draft, generation_docs)
    runtime_status = runtime_check.get("status")
    final_answer = draft
    action = "none"
    if runtime_status == "insufficient_evidence":
        final_answer = SAFE_ABSTENTION
        action = "abstain"
    elif runtime_status == "contradicted":
        final_answer, _ = runtime.api.llm.call_llm_with_context(
            correction_query(question, draft, runtime_check), generation_docs
        )
        action = "correct"
    if action == "abstain":
        # 固定拒答语不是待验证的事实答案，不再交给语义校验器重复评分。
        final_check = dict(runtime_check)
        final_check["message"] = (
            f"{runtime_check.get('message', '证据不足')}；系统已安全拒答"
        )
    else:
        final_check = runtime.checker.check(final_answer, generation_docs)

    aligned = "使用示例对应的中文问题" if rerank_query != question else "使用原始输入"
    summary = (
        f"**处理配置：** {shot_key}-shot ｜ 候选池 Top-{POOL_K} ｜ "
        f"生成上下文 Top-{len(generation_docs)}\n\n"
        f"**重排查询：** {aligned} ｜ **接口置信分数：** {float(confidence):.2f}（非严格概率）"
    )
    if getattr(runtime.api.llm, "use_fallback", False):
        summary = (
            "**运行警告：当前为模拟 fallback，页面回答不是真实 Qwen 生成结果，不能用于正式实验或演示。**\n\n"
            + summary
        )
    return {
        "answer": final_answer,
        "draft": draft,
        "verification": verification_markdown(runtime_check, final_check, action),
        "documents": document_rows(runtime, generation_docs),
        "summary": summary,
    }


DOC_HEADERS = ["重排名次", "原始名次", "文档 ID", "主题", "原始分数", "重排分数", "陷阱标记", "内容摘要"]


def submit(runtime: DemoRuntime, question: str, shot: str) -> tuple[Any, ...]:
    try:
        result = run_pipeline(runtime, question, shot)
        return (
            result["summary"],
            result["answer"],
            result["draft"],
            result["verification"],
            result["documents"],
        )
    except ValueError as error:
        return ("**输入提示：** " + str(error), "", "", "", [])
    except Exception:
        traceback.print_exc()
        return (
            "**处理失败：** 请检查终端日志、模型文件和依赖。",
            "本次处理失败，未生成可靠回答。",
            "",
            "**状态：** 运行错误；未将异常内容作为回答展示。",
            [],
        )


def build_ui(runtime: DemoRuntime) -> gr.Blocks:
    # 字体由下方 CSS 显式指定；Gradio 6 的字体主题列表存在兼容性问题。
    theme = gr.themes.Base(
        primary_hue="slate",
        neutral_hue="slate",
    )
    css = """
    :root {
      --body-background-fill: #FBFBFB;
      --body-text-color: #01020F;
      --block-background-fill: #FFFFFF;
      --block-border-color: #D8D8D8;
      --border-color-primary: #C8C8C8;
    }
    .gradio-container {
      width: 100% !important;
      min-width: 0 !important;
      max-width: 1160px !important;
      margin: 0 auto !important;
      padding: 36px 20px 64px !important;
      font-family: Helvetica, "Microsoft YaHei", "PingFang SC", sans-serif;
    }
    .main, .wrap, main, .column, .row, .form, .block {
      min-width: 0 !important;
    }
    .main, .wrap, main, .column {
      width: 100% !important;
      max-width: 100% !important;
    }
    .dataframe, .table-wrap {
      max-width: 100% !important;
      overflow-x: auto !important;
    }
    #app-title {font-size: 32px; line-height: 1.25; font-weight: 650; letter-spacing: -0.02em;}
    #app-intro {max-width: 760px; font-size: 16px; line-height: 1.75;}
    #question textarea {font-size: 16px; line-height: 1.65;}
    button {min-height: 44px; border-radius: 4px !important; transition: background-color 160ms ease, color 160ms ease;}
    button:focus-visible, textarea:focus-visible, input:focus-visible {
      outline: 2px solid #01020F !important; outline-offset: 3px;
    }
    .dataframe {font-size: 14px; line-height: 1.5;}
    .dataframe table {border-collapse: collapse;}
    .dataframe th, .dataframe td {border: 1px solid #D8D8D8 !important;}
    #final-answer textarea {font-size: 17px; line-height: 1.7; font-weight: 500;}
    #draft-box textarea {color: #3F3F46;}
    #footer-note {font-size: 13px; line-height: 1.7; border-top: 1px solid #D8D8D8; padding-top: 18px; margin-top: 28px;}
    @media (max-width: 640px) {
      .gradio-container {padding: 24px 12px 40px !important;}
      .main {padding: 12px 8px !important;}
      #app-title {font-size: 26px;}
      .row {flex-direction: column !important; align-items: stretch !important;}
      .row > button {width: 100% !important;}
      .dataframe {overflow-x: auto;}
    }
    @media (prefers-reduced-motion: reduce) {button {transition: none;}}
    """

    with gr.Blocks(title="低资源语言幻觉抑制 Demo", theme=theme, css=css) as demo:
        gr.Markdown("# 低资源语言幻觉抑制", elem_id="app-title")
        gr.Markdown(
            "对比式检索增强演示：跨语言检索、对比重排、真实生成、运行时事实校验与安全拒答。"
            "证据不足时系统不强行回答。",
            elem_id="app-intro",
        )

        question = gr.Textbox(
            label="低资源语言问题",
            placeholder="例如：Mongoliin soyorliin ontslog yu?",
            lines=3,
            elem_id="question",
        )
        with gr.Row():
            shot = gr.Radio(
                choices=["1-shot", "5-shot"],
                value="1-shot",
                label="重排器权重",
                info="两种设置分别加载独立训练的权重",
            )
            submit_button = gr.Button("检索并生成回答", variant="primary", size="lg")
            clear_button = gr.Button("清空", variant="secondary", size="lg")

        if runtime.examples:
            gr.Examples(
                examples=[[example, "1-shot"] for example in runtime.examples],
                inputs=[question, shot],
                label="示例问题（点击填入，再提交运行）",
            )

        summary = gr.Markdown()
        final_answer = gr.Textbox(
            label="系统最终回答",
            lines=5,
            interactive=False,
            elem_id="final-answer",
        )
        verification = gr.Markdown(label="事实校验与证据")
        with gr.Accordion("查看模型草稿（仅供审查，不替代最终回答）", open=False):
            draft = gr.Textbox(
                label="重排后首次生成的草稿",
                lines=8,
                interactive=False,
                elem_id="draft-box",
            )

        gr.Markdown("### 重排后的生成证据（Top-5）")
        documents = gr.Dataframe(
            headers=DOC_HEADERS,
            value=[],
            interactive=False,
            wrap=True,
            label="原始名次与重排名次可对照检查",
        )
        gr.Markdown(
            "说明：运行时校验不读取测试集正确答案。事实校验当前采用自动语义支持代理，"
            "不能替代人工事实核验；接口置信分数也不是严格概率。",
            elem_id="footer-note",
        )

        outputs = [summary, final_answer, draft, verification, documents]
        submit_button.click(
            fn=lambda q, s: submit(runtime, q, s),
            inputs=[question, shot],
            outputs=outputs,
        )
        question.submit(
            fn=lambda q, s: submit(runtime, q, s),
            inputs=[question, shot],
            outputs=outputs,
        )
        clear_button.click(
            fn=lambda: ("", "", "", "", "", []),
            inputs=None,
            outputs=[question, *outputs],
        )
    return demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="低资源语言对比式 RAG Gradio Demo")
    parser.add_argument("--data-dir", default="A/data", help="A 模块 JSON 所在目录")
    parser.add_argument("--encoder-path", default="models/LaBSE", help="本地 LaBSE 目录")
    parser.add_argument("--reranker-1shot-path", default="reranker_1shot.pt")
    parser.add_argument("--reranker-5shot-path", default="reranker_5shot.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="创建 Gradio 公网分享链接，默认关闭")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    runtime = DemoRuntime(args)
    demo = build_ui(runtime)
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=True,
        show_error=False,
    )


if __name__ == "__main__":
    main()
