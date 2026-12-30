import os
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer

_B_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_B_DIR)
_LOCAL_LABSE = str(Path(_ROOT) / "models" / "LaBSE")


class DualEncoder:
    def __init__(self, model_name: str = _LOCAL_LABSE, device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"DualEncoder loading {model_name}, device: {self.device}")
        self.model = SentenceTransformer(model_name, device=self.device)

    def encode(self, text_list: list[str], normalize_embeddings: bool = True) -> torch.Tensor:
        emb = self.model.encode(
            text_list,
            convert_to_tensor=True,
            normalize_embeddings=normalize_embeddings,
            device=self.device
        )
        return emb


if __name__ == "__main__":
    encoder = DualEncoder()
    test_texts = [
        "蒙古国的地理特征",
        "内蒙古自治区气候介绍",
        "Монгол орны газарзүйн онцлог",
        "维吾尔族传统风俗习惯是怎样的"
    ]

    feat = encoder.encode(test_texts)
    print(f"输入样本数量 B = {len(test_texts)}")
    print(f"输出张量 shape = {feat.shape}")

    assert len(feat.shape) == 2, "输出必须为二维张量 [B,768]"
    assert feat.size(1) == 768, "第二维必须等于768（LaBSE标准输出维度）"
print("✅ 自测通过：输出张量符合 [B, 768] 约定，可以交给C模块使用")
