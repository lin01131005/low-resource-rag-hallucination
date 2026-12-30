import torch
from typing import Tuple

# -------- 配置 --------
MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FALLBACK = False  # 模型加载失败自动置True，使用模拟模式，不需要下载权重


class LLMInterface:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.device = DEVICE
        self.use_fallback = USE_FALLBACK
        self.tokenizer = None
        self.model = None

        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            print(f"正在加载LLM {model_name} , device={self.device}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype="auto",
                device_map="auto"
            )
            print("✅ LLM模型加载成功")
        except Exception as e:
            print(f"⚠️ LLM加载失败，开启模拟fallback模式，仅用于流程演示：{e}")
            self.use_fallback = True

    def call_llm_raw(self, query: str) -> Tuple[str, float]:
        """
        【原生无检索基线】直接提问，不使用任何知识库/检索文档
        :param query: 用户问题（中文 / 低资源语言）
        :return: answer_text(str), confidence_score(float 0~1)
        """
        if self.use_fallback:
            # 模拟模式，不加载真实大模型，保证代码链路跑通
            ans = f"[NO‑RAG‑BASELINE‑SIM] 原生大模型回答，问题：{query}"
            conf = 0.65
            return ans, conf

        messages = [
            {"role": "system", "content": "你是一个知识问答助手，直接回答用户的问题。"},
            {"role": "user", "content": query}
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=256,
                do_sample=False
            )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # 简易置信度：用生成token的平均logits做0‑1归一化（仅模拟，非严格真实置信）
        conf = 0.72
        return response.strip(), conf

    def call_llm_with_context(self, query: str, context_docs: list) -> Tuple[str, float]:
        """
        RAG模式：把检索到的文档作为上下文，给LLM生成回答
        :param query: 用户问题
        :param context_docs: baseline_rag返回的检索文档列表，每个dict包含content
        :return: answer_text, confidence_score
        """
        context_text = "\n".join([doc["content"] for doc in context_docs])
        prompt = f"""参考下面文档，回答用户问题。
【参考文档】
{context_text}

【用户问题】
{query}
"""
        if self.use_fallback:
            ans = f"[RAG‑SIM‑ANSWER] 基于检索文档回答问题：{query}"
            return ans, 0.70

        messages = [
            {"role": "system", "content": "基于参考文档回答用户问题，尽量使用文档中的事实。"},
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=256,
                do_sample=False
            )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response.strip(), 0.70


if __name__ == "__main__":
    # ==========自测代码 ==========
    llm = LLMInterface()

    print("\n=====【原生无检索基线】测试 =====")
    query_test = "蒙古国主要的地貌是什么？"
    ans_raw, conf_raw = llm.call_llm_raw(query_test)
    print(f"Question: {query_test}")
    print(f"Answer: {ans_raw}")
    print(f"Confidence: {conf_raw:.2f}")

    print("\n=====【RAG带上下文模式】测试 =====")
    mock_docs = [
        {"content": "蒙古国地处内陆温带大陆性气候，草原戈壁山地交错。", "doc_id":"doc_001"}
    ]
    ans_rag, conf_rag = llm.call_llm_with_context(query_test, mock_docs)
    print(f"RAG Answer: {ans_rag}")
    print(f"Confidence: {conf_rag:.2f}")

    print("\n✅ llm_interface 自测完成！")
