"""
成员C：对比式重排模块（二次返工版 + 5shot修复）
P0-1 数据隔离：按 pair_group 划分 train/val/test，断言 query_id/gt_doc/pair_group 交集为 0。
P0-2 真实硬负样本：仅对 train 查询调 B InferenceAPI，保存 retrieved_noise + retrieval_rank + score。
P0-3 1-shot/5-shot：1-shot 仅 gt 正样本；5-shot 按 episode_query_id 读取
     5_shot_episodes 的真实 support_set_5shot，将其中非 trap 其他实体文档作为
     support_other_entity 负样本；两套权重分开保存。
P1  查询感知 + 混合打分（cos + MLP），L2 normalize。
"""

import json
import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

# ---------- 配置 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(BASE_DIR, "knowledge_base.json")
TRAPS_PATH = os.path.join(BASE_DIR, "traps.json")
EPISODES_PATH = os.path.join(BASE_DIR, "episodes.json")
ENCODER_NAME = str(Path(BASE_DIR) / "models" / "LaBSE")

SPLIT_DIR = os.path.join(BASE_DIR, "splits")
TRAIN_EPISODES_PATH = os.path.join(SPLIT_DIR, "train_episodes.json")
VAL_EPISODES_PATH = os.path.join(SPLIT_DIR, "val_episodes.json")
TEST_EPISODES_PATH = os.path.join(SPLIT_DIR, "test_episodes.json")
TRAIN_TRIPLES_1SHOT = os.path.join(SPLIT_DIR, "train_triples_1shot.json")
TRAIN_TRIPLES_5SHOT = os.path.join(SPLIT_DIR, "train_triples_5shot.json")
HARD_NEG_PATH = os.path.join(SPLIT_DIR, "hard_negatives_train.json")
ISOLATION_REPORT_PATH = os.path.join(SPLIT_DIR, "isolation_check.json")

RERANKER_1SHOT = os.path.join(BASE_DIR, "reranker_1shot.pt")
RERANKER_5SHOT = os.path.join(BASE_DIR, "reranker_5shot.pt")

EMBED_DIM = 768
TEMPERATURE = 0.07
BATCH_SIZE = 16
EPOCHS = 4
LR = 3e-4
WEIGHT_DECAY = 1e-2
DROPOUT = 0.3
COS_WEIGHT = 1.0
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_topic(doc_id, kb_map):
    return kb_map.get(doc_id, {}).get("topic", "")


def get_pair_group(doc_id, kb_map):
    return kb_map.get(doc_id, {}).get("pair", "")


# ---------- P0-1: 划分 + 隔离断言 ----------
def build_splits(force=False):
    os.makedirs(SPLIT_DIR, exist_ok=True)
    need = [TRAIN_EPISODES_PATH, VAL_EPISODES_PATH, TEST_EPISODES_PATH]
    if not force and all(os.path.exists(p) for p in need):
        print("[C] Episode splits already exist, skip regeneration.")
        return load_json(KB_PATH)

    kb = load_json(KB_PATH)
    kb_map = {d["doc_id"]: d for d in kb}
    episodes_data = load_json(EPISODES_PATH)
    eps1 = episodes_data.get("1_shot_episodes", [])
    eps5 = episodes_data.get("5_shot_episodes", [])
    eps5_by_qid = {
        ep.get("episode_query_id"): ep for ep in eps5 if ep.get("episode_query_id")
    }
    missing_5shot = [
        ep.get("episode_query_id") for ep in eps1
        if ep.get("episode_query_id") not in eps5_by_qid
    ]
    if missing_5shot:
        raise ValueError(f"以下查询缺少对应的 5-shot episode：{missing_5shot}")

    pair_groups = sorted({get_pair_group(ep.get("ground_truth_doc_id"), kb_map) for ep in eps1})
    rng = random.Random(SEED)
    rng.shuffle(pair_groups)
    n_pg = len(pair_groups)
    test_pg = set(pair_groups[: max(1, n_pg // 3)])
    val_pg = set(pair_groups[max(1, n_pg // 3): max(2, 2 * n_pg // 3)])
    train_pg = set(pair_groups) - test_pg - val_pg

    train_eps = [ep for ep in eps1 if get_pair_group(ep.get("ground_truth_doc_id"), kb_map) in train_pg]
    val_eps = [ep for ep in eps1 if get_pair_group(ep.get("ground_truth_doc_id"), kb_map) in val_pg]
    test_eps = [ep for ep in eps1 if get_pair_group(ep.get("ground_truth_doc_id"), kb_map) in test_pg]

    if not train_eps or not val_eps or not test_eps:
        idx = list(range(len(eps1)))
        rng2 = random.Random(SEED)
        rng2.shuffle(idx)
        n = len(idx)
        n_test = max(1, n // 3)
        n_val = max(1, n // 3)
        n_train = max(1, n - n_test - n_val)
        train_eps = [eps1[i] for i in idx[:n_train]]
        val_eps = [eps1[i] for i in idx[n_train:n_train + n_val]]
        test_eps = [eps1[i] for i in idx[n_train + n_val:]]

    def pack(eps):
        out = []
        for ep in eps:
            gt_id = ep.get("ground_truth_doc_id")
            qid = ep.get("episode_query_id")
            ep5 = eps5_by_qid[qid]
            if ep5.get("ground_truth_doc_id") != gt_id:
                raise ValueError(f"{qid} 的 1-shot 与 5-shot 正确文档不一致")
            support_1shot = ep.get("support_set", [])
            support_5shot = ep5.get("support_set", [])
            if len(support_5shot) <= len(support_1shot):
                raise ValueError(
                    f"{qid} 的 5-shot 支持集未多于 1-shot："
                    f"{len(support_5shot)} <= {len(support_1shot)}"
                )
            out.append({
                "episode_query_id": qid,
                "ground_truth_doc_id": gt_id,
                "pair_group": get_pair_group(gt_id, kb_map),
                "zh_question": ep.get("zh_question"),
                "low_resource_question": ep.get("low_resource_question"),
                "support_set": support_1shot,
                "support_set_5shot": support_5shot,
            })
        return {"seed": SEED, "episodes": out}

    save_json(pack(train_eps), TRAIN_EPISODES_PATH)
    save_json(pack(val_eps), VAL_EPISODES_PATH)
    save_json(pack(test_eps), TEST_EPISODES_PATH)

    train_q = {ep.get("episode_query_id") for ep in train_eps}
    val_q = {ep.get("episode_query_id") for ep in val_eps}
    test_q = {ep.get("episode_query_id") for ep in test_eps}
    train_gt = {ep.get("ground_truth_doc_id") for ep in train_eps}
    val_gt = {ep.get("ground_truth_doc_id") for ep in val_eps}
    test_gt = {ep.get("ground_truth_doc_id") for ep in test_eps}
    train_pg_set = {get_pair_group(ep.get("ground_truth_doc_id"), kb_map) for ep in train_eps}
    val_pg_set = {get_pair_group(ep.get("ground_truth_doc_id"), kb_map) for ep in val_eps}
    test_pg_set = {get_pair_group(ep.get("ground_truth_doc_id"), kb_map) for ep in test_eps}

    report = {
        "seed": SEED,
        "n_train": len(train_eps), "n_val": len(val_eps), "n_test": len(test_eps),
        "query_id_overlap_train_val": sorted(train_q & val_q),
        "query_id_overlap_train_test": sorted(train_q & test_q),
        "gt_doc_overlap_train_val": sorted(train_gt & val_gt),
        "gt_doc_overlap_train_test": sorted(train_gt & test_gt),
        "pair_group_overlap_train_val": sorted(train_pg_set & val_pg_set),
        "pair_group_overlap_train_test": sorted(train_pg_set & test_pg_set),
    }
    save_json(report, ISOLATION_REPORT_PATH)
    print(f"[C] Splits saved: train={len(train_eps)}, val={len(val_eps)}, test={len(test_eps)}")
    print(f"[C] Isolation report: {ISOLATION_REPORT_PATH}")
    if report["query_id_overlap_train_val"] or report["query_id_overlap_train_test"]:
        raise AssertionError("P0-1 失败：train 与 val/test 存在查询ID交集")
    if report["pair_group_overlap_train_val"] or report["pair_group_overlap_train_test"]:
        raise AssertionError("P0-1 失败：pair_group 存在交集，需按实体对严格划分")
    return kb_map


# ---------- P0-2: 真实 Top-K 硬负样本 ----------
def build_hard_negatives(force=False):
    if not force and os.path.exists(HARD_NEG_PATH):
        print("[C] Hard negatives already exist, skip regeneration.")
        return load_json(HARD_NEG_PATH)

    train_data = load_json(TRAIN_EPISODES_PATH)["episodes"]
    import sys
    sys.path.insert(0, os.path.join(BASE_DIR, "B"))
    from baseline_rag import BaselineRAG

    # 构造硬负样本只需检索，不调用 api.run，避免加载 Qwen 和生成无关答案。
    rag = BaselineRAG(kb_path=KB_PATH, top_k=15)
    hard = {}
    print(f"[C] Building real retrieval hard negatives for {len(train_data)} train queries...")
    for ep in train_data:
        qid = ep.get("episode_query_id")
        q = ep.get("low_resource_question")
        gt_id = ep.get("ground_truth_doc_id")
        try:
            retrieved = rag.retrieve(q, top_k=15)
            items = []
            for rank, d in enumerate(retrieved, start=1):
                did = d.get("doc_id")
                if not did or did == gt_id:
                    continue
                items.append({
                    "doc_id": did,
                    "retrieval_rank": rank,
                    "score": d.get("score", 0.0),
                })
            hard[qid] = {"gt_doc_id": gt_id, "retrieved": items}
        except Exception as e:
            print(f"[C] hard negative failed for {qid}: {e}")
            hard[qid] = {"gt_doc_id": gt_id, "retrieved": []}
    save_json(hard, HARD_NEG_PATH)
    return hard


# ---------- P0-3: 1-shot / 5-shot 三元组 ----------
def build_triples(force=False):
    need = [TRAIN_TRIPLES_1SHOT, TRAIN_TRIPLES_5SHOT]
    if not force and all(os.path.exists(p) for p in need):
        print("[C] Triples already exist, skip regeneration.")
        return

    kb = load_json(KB_PATH)
    kb_map = {d["doc_id"]: d for d in kb}
    traps = load_json(TRAPS_PATH)
    train_data = load_json(TRAIN_EPISODES_PATH)["episodes"]
    hard = build_hard_negatives(force=force)

    train_gt_ids = {ep.get("ground_truth_doc_id") for ep in train_data}
    traps_map = {}
    for t in traps:
        if t["positive_doc_id"] in train_gt_ids:
            traps_map[t["positive_doc_id"]] = t["negative_trap_doc_id"]

    rng = random.Random(SEED)

    def sample_random_neg(pos_id, trap_id, n=1):
        exclude = {pos_id}
        if trap_id:
            exclude.add(trap_id)
        pool = [d for d in kb_map if d not in exclude]
        return rng.sample(pool, min(n, len(pool))) if pool else []

    def collect_triples(shot):
        triples = []
        for ep in train_data:
            qid = ep.get("episode_query_id")
            qtext = ep.get("zh_question") or ep.get("low_resource_question", "")
            gt_id = ep.get("ground_truth_doc_id")
            if not gt_id or gt_id not in kb_map:
                continue

            pos_ids = [gt_id]
            support_other_negs = []
            if shot == "5shot":
                gt_topic = get_topic(gt_id, kb_map)
                support_5shot = ep.get("support_set_5shot")
                if not support_5shot:
                    raise ValueError(
                        f"{qid} 缺少 support_set_5shot；请重新运行 build_splits(force=True)"
                    )
                for sdoc in support_5shot:
                    sdid = sdoc.get("doc_id")
                    if not sdid or sdid == gt_id or sdid not in kb_map:
                        continue
                    # 统一用 kb_map 回查 is_trap，避免 support_set 字段缺失
                    if kb_map[sdid].get("is_trap"):
                        continue
                    if get_topic(sdid, kb_map) == gt_topic:
                        pos_ids.append(sdid)
                    else:
                        support_other_negs.append(sdid)
                pos_ids = list(dict.fromkeys(pos_ids))
                support_other_negs = list(dict.fromkeys(support_other_negs))
                if not support_other_negs:
                    raise ValueError(
                        f"{qid} 的真实 5-shot 支持集没有可用的其他实体文档；"
                        "请检查 A 数据，不再用随机样本冒充 5-shot 支持信息"
                    )

            trap_neg = traps_map.get(gt_id)
            real_neg_items = hard.get(qid, {}).get("retrieved", [])

            for pid in pos_ids:
                if trap_neg and trap_neg in kb_map and trap_neg != pid:
                    triples.append({
                        "query_id": qid, "query_text": qtext,
                        "positive_doc_id": pid, "negative_doc_id": trap_neg,
                        "negative_type": "counterpart_trap",
                    })
                for item in real_neg_items[:5]:
                    nid = item["doc_id"]
                    if nid == pid or nid not in kb_map:
                        continue
                    triples.append({
                        "query_id": qid, "query_text": qtext,
                        "positive_doc_id": pid, "negative_doc_id": nid,
                        "negative_type": "retrieved_noise",
                        "retrieval_rank": item["retrieval_rank"],
                        "retrieval_score": item["score"],
                    })
                for nid in sample_random_neg(pid, trap_neg, n=1):
                    triples.append({
                        "query_id": qid, "query_text": qtext,
                        "positive_doc_id": pid, "negative_doc_id": nid,
                        "negative_type": "random_noise",
                    })
                # 5-shot 专属：真实 support_set_5shot 中其他实体文档作为额外负样本
                for nid in support_other_negs:
                    if nid != pid:
                        triples.append({
                            "query_id": qid, "query_text": qtext,
                            "positive_doc_id": pid, "negative_doc_id": nid,
                            "negative_type": "support_other_entity",
                        })
        return triples

    t1 = collect_triples("1shot")
    t5 = collect_triples("5shot")
    save_json(t1, TRAIN_TRIPLES_1SHOT)
    save_json(t5, TRAIN_TRIPLES_5SHOT)
    print(f"[C] Triples saved: 1shot={len(t1)}, 5shot={len(t5)}")
    if len(t5) <= len(t1):
        raise AssertionError("P0-3 失败：5-shot 三元组未多于 1-shot")
    val_ids = {ep.get("episode_query_id") for ep in load_json(VAL_EPISODES_PATH)["episodes"]}
    test_ids = {ep.get("episode_query_id") for ep in load_json(TEST_EPISODES_PATH)["episodes"]}
    leak = {t["query_id"] for t in t1 + t5} & (val_ids | test_ids)
    if leak:
        raise AssertionError(f"P0-1 失败：训练三元组含 val/test query_id: {leak}")


# ---------- Dataset & Model ----------
class TripleDataset(Dataset):
    def __init__(self, triples, kb_map, tokenizer, max_len=128):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.samples = []
        for t in triples:
            pid = t["positive_doc_id"]
            nid = t["negative_doc_id"]
            if pid in kb_map and nid in kb_map:
                self.samples.append((t.get("query_text", ""), kb_map[pid]["content"], kb_map[nid]["content"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        q, p, n = self.samples[idx]
        qe = self.tokenizer(q, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        pe = self.tokenizer(p, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        ne = self.tokenizer(n, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        return {
            "q_input_ids": qe["input_ids"].squeeze(0), "q_attention_mask": qe["attention_mask"].squeeze(0),
            "pos_input_ids": pe["input_ids"].squeeze(0), "pos_attention_mask": pe["attention_mask"].squeeze(0),
            "neg_input_ids": ne["input_ids"].squeeze(0), "neg_attention_mask": ne["attention_mask"].squeeze(0),
        }


class ContrastiveReranker(nn.Module):
    def __init__(self, encoder_name=ENCODER_NAME, embed_dim=EMBED_DIM):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.scorer = nn.Sequential(
            nn.Linear(embed_dim * 2, 256), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(256, 1)
        )

    def encode_text(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]

    def score_pair(self, query_emb, doc_emb):
        q = F.normalize(query_emb, dim=-1)
        d = F.normalize(doc_emb, dim=-1)
        cos = (q * d).sum(dim=-1)
        mlp = self.scorer(torch.cat([q, d], dim=-1)).squeeze(-1)
        return COS_WEIGHT * cos + mlp


def train_reranker(shot="1shot"):
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME, local_files_only=True)
    kb_map = {d["doc_id"]: d for d in load_json(KB_PATH)}
    triples = load_json(TRAIN_TRIPLES_1SHOT if shot == "1shot" else TRAIN_TRIPLES_5SHOT)
    dataset = TripleDataset(triples, kb_map, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = ContrastiveReranker().to(DEVICE)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)
    print(f"[C] Training {shot} reranker on {len(dataset)} triples...")
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for batch in loader:
            q_ids = batch["q_input_ids"].to(DEVICE); q_mask = batch["q_attention_mask"].to(DEVICE)
            p_ids = batch["pos_input_ids"].to(DEVICE); p_mask = batch["pos_attention_mask"].to(DEVICE)
            n_ids = batch["neg_input_ids"].to(DEVICE); n_mask = batch["neg_attention_mask"].to(DEVICE)
            with torch.no_grad():
                q_emb = model.encode_text(q_ids, q_mask)
                p_emb = model.encode_text(p_ids, p_mask)
                n_emb = model.encode_text(n_ids, n_mask)
            pos_scores = model.score_pair(q_emb, p_emb)
            neg_scores = model.score_pair(q_emb, n_emb)
            logits = torch.stack([pos_scores, neg_scores], dim=-1)
            labels = torch.zeros(q_ids.size(0), dtype=torch.long, device=DEVICE)
            loss = F.cross_entropy(logits / TEMPERATURE, labels)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch+1}/{EPOCHS}, loss={total_loss/len(loader):.4f}")

    save_path = RERANKER_1SHOT if shot == "1shot" else RERANKER_5SHOT
    torch.save(model.state_dict(), save_path)
    print(f"[C] {shot} reranker saved to {save_path}")
    return model, tokenizer


class RerankerInference:
    def __init__(self, model_path=None, shot="1shot", auto_train_if_missing=True):
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME, local_files_only=True)
        self.kb_map = {d["doc_id"]: d for d in load_json(KB_PATH)}
        if model_path is None:
            model_path = RERANKER_1SHOT if shot == "1shot" else RERANKER_5SHOT
        if os.path.exists(model_path):
            print(f"[C] Loading reranker weights from {model_path}")
            self.model = ContrastiveReranker()
            self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        elif auto_train_if_missing:
            print(f"[C] Reranker weights not found ({model_path}), starting training ({shot})...")
            self.model, _ = train_reranker(shot=shot)
        else:
            raise FileNotFoundError(model_path)
        self.model.to(DEVICE); self.model.eval()

    @torch.no_grad()
    def rerank(self, query_text, retrieved_docs, top_k=None):
        if not retrieved_docs:
            return []
        q_enc = self.tokenizer(query_text, truncation=True, max_length=128, padding=True, return_tensors="pt").to(DEVICE)
        q_emb = self.model.encode_text(q_enc["input_ids"], q_enc["attention_mask"])
        scored = []
        for orig_idx, doc in enumerate(retrieved_docs):
            content = doc.get("content", "") or self.kb_map.get(doc.get("doc_id"), {}).get("content", "")
            d_enc = self.tokenizer(content, truncation=True, max_length=128, padding=True, return_tensors="pt").to(DEVICE)
            d_emb = self.model.encode_text(d_enc["input_ids"], d_enc["attention_mask"])
            score = self.model.score_pair(q_emb, d_emb).item()
            scored.append((doc, score, orig_idx))
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)
        result = []
        for rank, (doc, sc, orig_idx) in enumerate(ranked, start=1):
            dc = dict(doc); dc["rerank_score"] = sc; dc["orig_rank"] = orig_idx; dc["rerank_rank"] = rank
            result.append(dc)
        return result[:top_k] if top_k else result


def evaluate_ranking_on_split(split_path, shot="1shot", top_k=15):
    eps = load_json(split_path)["episodes"]
    import sys
    sys.path.insert(0, os.path.join(BASE_DIR, "B"))
    from baseline_rag import BaselineRAG
    rag = BaselineRAG(kb_path=KB_PATH, top_k=top_k)
    reranker = RerankerInference(shot=shot)

    base_t1 = base_r5 = 0; base_mrr = 0.0
    t1 = r5 = 0; mrr = 0.0
    details = []
    for ep in eps:
        q = ep.get("zh_question") or ep.get("low_resource_question", "")
        gt_id = ep.get("ground_truth_doc_id")
        retrieved = rag.retrieve(ep.get("low_resource_question", q), top_k=top_k)
        br = next((i for i, d in enumerate(retrieved, 1) if d.get("doc_id") == gt_id), None)
        if br == 1: base_t1 += 1
        if br and br <= 5: base_r5 += 1
        if br: base_mrr += 1.0 / br
        reranked = reranker.rerank(q, retrieved)
        rr = next((i for i, d in enumerate(reranked, 1) if d.get("doc_id") == gt_id), None)
        if rr == 1: t1 += 1
        if rr and rr <= 5: r5 += 1
        if rr: mrr += 1.0 / rr
        details.append({"episode_id": ep.get("episode_query_id"), "gt_doc_id": gt_id,
                        "baseline_rank": br, "rerank_rank": rr,
                        "top1_doc_id": reranked[0].get("doc_id") if reranked else None})
    n = max(1, len(eps))
    out = {"split": os.path.basename(split_path), "shot": shot, "n": len(eps),
           "baseline_top1": base_t1/n, "baseline_recall@5": base_r5/n, "baseline_mrr": base_mrr/n,
           "top1": t1/n, "recall@5": r5/n, "mrr": mrr/n, "details": details}
    save_json(out, os.path.join(BASE_DIR, f"val_ranking_{shot}_{os.path.basename(split_path).replace('.json','')}.json"))
    print(f"[C] Eval {out['split']} ({shot}, n={len(eps)}): "
          f"baseline top1={out['baseline_top1']:.3f}, r@5={out['baseline_recall@5']:.3f}, mrr={out['baseline_mrr']:.3f} | "
          f"rerank top1={out['top1']:.3f}, r@5={out['recall@5']:.3f}, mrr={out['mrr']:.3f}")
    return out


if __name__ == "__main__":
    print(f"[C] Device: {DEVICE}")
    build_splits(force=True)
    # build_triples 内部会且只会构造一次硬负样本，避免重复加载编码器。
    build_triples(force=True)
    if not os.path.exists(RERANKER_1SHOT):
        train_reranker("1shot")
    if not os.path.exists(RERANKER_5SHOT):
        train_reranker("5shot")
    evaluate_ranking_on_split(VAL_EPISODES_PATH, "1shot", top_k=15)
    evaluate_ranking_on_split(VAL_EPISODES_PATH, "5shot", top_k=15)
    evaluate_ranking_on_split(TEST_EPISODES_PATH, "1shot", top_k=15)
    print("[C] Reranker ready.")