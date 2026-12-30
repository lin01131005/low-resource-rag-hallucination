"""
成员C：导出重排前后特征 + t-SNE对比图（二次返工版）
- 使用 splits/test_episodes.json（无则先 build_splits）
- 候选池 top_k=15，重排前后各取 top-5，与 run_ablation 口径一致
- 输出 features_rerank.npz、tsne_coords_2d.npz、tsne_before_after.png
"""

import json
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "B"))
sys.path.insert(0, BASE_DIR)

from B.inference_api import InferenceAPI
from contrastive_reranker import RerankerInference, TEST_EPISODES_PATH, build_splits

KB_PATH = os.path.join(BASE_DIR, "knowledge_base.json")
OUT_NPZ = os.path.join(BASE_DIR, "features_rerank.npz")
OUT_COORDS = os.path.join(BASE_DIR, "tsne_coords_2d.npz")
OUT_PNG = os.path.join(BASE_DIR, "tsne_before_after.png")
TOP_K_POOL = 15
EVAL_TOP_K = 5


def safe_unpack(res):
    if isinstance(res, tuple) and len(res) == 4:
        return res
    raise ValueError(f"Unexpected API return: {type(res)}")


def get_topic(doc, kb_map):
    t = doc.get("topic", "")
    if not t and doc.get("doc_id") in kb_map:
        t = kb_map[doc["doc_id"]].get("topic", "")
    return t


def encode_doc(reranker, content):
    enc = reranker.tokenizer(content, truncation=True, max_length=128, padding=True, return_tensors="pt")
    dev = next(reranker.model.parameters()).device
    with torch.no_grad():
        emb = reranker.model.encode_text(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
    return emb.cpu().numpy().flatten()


def collect_features():
    if not os.path.exists(TEST_EPISODES_PATH):
        build_splits()
    episodes = json.load(open(TEST_EPISODES_PATH, "r", encoding="utf-8"))["episodes"]
    kb_map = {d["doc_id"]: d for d in json.load(open(KB_PATH, "r", encoding="utf-8"))}
    api = InferenceAPI(kb_path=KB_PATH, top_k=TOP_K_POOL)
    reranker = RerankerInference(shot="1shot")

    before_vecs, after_vecs, lb, la, dib, dia = [], [], [], [], [], []
    for ep in episodes:
        q = ep.get("low_resource_question")
        zh_q = ep.get("zh_question", q)
        gt_id = ep.get("ground_truth_doc_id")
        gt_topic = kb_map.get(gt_id, {}).get("topic", "")
        _, retrieved, _, _ = safe_unpack(api.run(q))
        for doc in retrieved[:EVAL_TOP_K]:
            content = doc.get("content", "") or kb_map.get(doc.get("doc_id"), {}).get("content", "")
            if not content: continue
            before_vecs.append(encode_doc(reranker, content))
            lb.append(1 if get_topic(doc, kb_map) == gt_topic else 0)
            dib.append(doc.get("doc_id", ""))
        reranked = reranker.rerank(zh_q, retrieved)
        for doc in reranked[:EVAL_TOP_K]:
            content = doc.get("content", "") or kb_map.get(doc.get("doc_id"), {}).get("content", "")
            if not content: continue
            after_vecs.append(encode_doc(reranker, content))
            la.append(1 if get_topic(doc, kb_map) == gt_topic else 0)
            dia.append(doc.get("doc_id", ""))
    before = np.array(before_vecs); after = np.array(after_vecs)
    np.savez(OUT_NPZ, features_before=before, features_after=after,
             labels_before=np.array(lb), labels_after=np.array(la),
             doc_ids_before=np.array(dib), doc_ids_after=np.array(dia))
    print(f"[C] Features saved: before={before.shape}, after={after.shape}")
    return before, after, np.array(lb), np.array(la)


def compute_tsne(vecs):
    if len(vecs) < 5:
        return np.zeros((len(vecs), 2))
    perplexity = min(30, max(5, len(vecs) - 1))
    return TSNE(n_components=2, perplexity=perplexity, random_state=42, init="random", n_jobs=1).fit_transform(vecs)


def plot_tsne(before, after, lb, la):
    bc = compute_tsne(before); ac = compute_tsne(after)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, coords, labels, title in [(axes[0], bc, lb, "Before Rerank"), (axes[1], ac, la, "After Rerank")]:
        if len(coords) < 5:
            ax.text(0.5, 0.5, "Insufficient samples", ha="center"); continue
        colors = ["tab:red" if l == 1 else "tab:blue" for l in labels]
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=50, alpha=0.7)
        ax.set_title(f"{title} (red=correct topic, blue=noise)")
        ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout(); plt.savefig(OUT_PNG, dpi=150); plt.close()
    np.savez(OUT_COORDS, before_coords=bc, after_coords=ac, labels_before=lb, labels_after=la)
    print(f"[C] t-SNE saved: {OUT_PNG}, {OUT_COORDS}")


if __name__ == "__main__":
    b, a, lb, la = collect_features()
    plot_tsne(b, a, lb, la)