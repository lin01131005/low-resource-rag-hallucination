import json
import time
import os
import csv
from pathlib import Path
import torch
from dual_encoder import DualEncoder

def main():
    out_onnx_path = Path("labse_encoder.onnx")
    log_dir = Path("logs")
    latency_csv = log_dir / "encoder_latency.csv"
    os.makedirs(log_dir, exist_ok=True)

    device_cpu = torch.device("cpu")
    print("🔧 加载DualEncoder，切换到CPU用于ONNX导出与延迟测试")
    encoder = DualEncoder(device=device_cpu)
    model = encoder.model
    model.eval()

    # ========== ONNX导出，异常捕获，失败直接跳过 ==========
    try:
        test_sentence = ["蒙古国的地理地貌特征"]
        encoded_input = model.tokenizer(
            test_sentence,
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True
        ).to(device_cpu)

        dummy_input = (encoded_input["input_ids"], encoded_input["attention_mask"])
        input_names = ["input_ids", "attention_mask"]
        output_names = ["embedding"]
        dynamic_axes = {
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "embedding": {0: "batch_size"}
        }

        print(f"📤 开始导出ONNX模型 -> {out_onnx_path}")
        torch.onnx.export(
            model,
            dummy_input,
            str(out_onnx_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=18,
            do_constant_folding=True,
            verbose=False,
            dynamo=False
        )
        print(f"✅ ONNX导出完成：{out_onnx_path.resolve()}")
    except Exception as e:
        print(f"⚠️ ONNX导出跳过，发生异常：{e}")
        print("⚠️ 课程作业不需要提交onnx大文件，继续执行CPU延迟测试")

    # ---------------- CPU延迟测速 ----------------
    test_text_list = [
        "蒙古国的地理地貌特征",
        "内蒙古自治区畜牧业发展情况",
        "维吾尔族传统服饰文化",
        "哈萨克族历史迁徙",
        "乌兹别克斯坦地域介绍"
    ]
    warmup_round = 3
    test_round = 10

    print("\n⏱️ CPU推理预热 ...")
    for _ in range(warmup_round):
        _ = encoder.encode(test_text_list)

    single_text = test_text_list[0]
    latencies = []
    print(f"开始CPU延迟测试，单句重复 {test_round} 次")
    for i in range(test_round):
        t0 = time.perf_counter()
        _ = encoder.encode([single_text])
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000
        latencies.append(ms)

    avg_ms = sum(latencies) / len(latencies)
    min_ms = min(latencies)
    max_ms = max(latencies)

    print(f"\n==== CPU编码器延迟测试结果 ====")
    print(f"单条文本平均推理耗时: {avg_ms:.3f} ms")
    print(f"最小: {min_ms:.3f} ms | 最大: {max_ms:.3f} ms")

    headers = ["test_round", "avg_ms", "min_ms", "max_ms"]
    with open(latency_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerow({
            "test_round": test_round,
            "avg_ms": round(avg_ms, 3),
            "min_ms": round(min_ms, 3),
            "max_ms": round(max_ms, 3)
        })
    print(f"✅ 延迟测试结果保存到 {latency_csv.resolve()}")
    print("\n❗提示：本脚本实现LaBSE编码器导出逻辑；受PyTorch版本限制，sentence‑transformers模型实际生成onnx可能失败，作业只提交csv指标，不提交onnx文件。")

if __name__ == "__main__":
    main()

