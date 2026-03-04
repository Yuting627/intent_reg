"""微调后的深度学习意图分类：加载 HuggingFace 文本分类模型进行预测"""
from pathlib import Path
from typing import Optional

from app.core.config import get_settings


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


_finetuned_classifier: Optional["FinetunedClassifier"] = None


class FinetunedClassifier:
    """加载微调后的 Transformers 序列分类模型，提供 predict(text) -> (intent, confidence)。"""

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._id2label = None
        self._loaded = False

    def _ensure_env(self) -> None:
        import os
        cache_dir = _project_root() / ".cache" / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if "HF_HOME" not in os.environ:
            os.environ["HF_HOME"] = str(cache_dir)
        if "TRANSFORMERS_CACHE" not in os.environ:
            os.environ["TRANSFORMERS_CACHE"] = str(cache_dir)
        if "HF_HUB_CACHE" not in os.environ:
            os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
        if "TORCH_HOME" not in os.environ:
            os.environ["TORCH_HOME"] = str(_project_root() / ".cache" / "torch")

    def load(self) -> bool:
        """从配置路径加载微调后的模型与 tokenizer。"""
        if self._loaded:
            return True
        settings = get_settings()
        use_finetuned = getattr(settings.ml, "use_finetuned", False)
        if not use_finetuned:
            return False
        path = getattr(settings.ml, "finetuned_model_path", "models/finetuned_intent")
        if not Path(path).is_absolute():
            path = str(_project_root() / path)
        path = Path(path)
        if not path.exists() or not (path / "config.json").exists():
            return False
        self._ensure_env()
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(path)
            self._model = AutoModelForSequenceClassification.from_pretrained(path)
            self._model.eval()
            config = self._model.config
            if hasattr(config, "id2label") and config.id2label:
                self._id2label = {int(k): v for k, v in config.id2label.items()}
            else:
                label_path = path / "label2id.json"
                if label_path.exists():
                    import json
                    with open(label_path, "r", encoding="utf-8") as f:
                        id2label = json.load(f)
                    self._id2label = {int(v): k for k, v in id2label.items()}
                else:
                    self._id2label = {i: str(i) for i in range(config.num_labels)}
            self._loaded = True
            return True
        except Exception as e:
            raise RuntimeError(f"加载微调模型失败: {e}") from e

    def predict(self, text: str) -> Optional[tuple[str, float]]:
        """
        预测单条文本的意图。
        返回 (intent, confidence)，置信度低于 min_confidence 时返回 None。
        """
        if not self._loaded and not self.load():
            return None
        if not text or not text.strip():
            return None
        settings = get_settings()
        min_conf = getattr(settings.ml, "min_confidence", 0.5)
        try:
            import torch
            inputs = self._tokenizer(
                text.strip(),
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True,
            )
            with torch.no_grad():
                out = self._model(**inputs)
            probs = out.logits.softmax(dim=-1).squeeze()
            if probs.dim() == 0:
                probs = probs.unsqueeze(0)
            idx = int(probs.argmax().item())
            confidence = float(probs[idx].item())
            if confidence < min_conf:
                return None
            intent = self._id2label.get(idx, "未知意图")
            return (intent, confidence)
        except Exception as e:
            raise RuntimeError(f"微调模型预测失败: {e}") from e


def get_finetuned_classifier() -> FinetunedClassifier:
    global _finetuned_classifier
    if _finetuned_classifier is None:
        _finetuned_classifier = FinetunedClassifier()
    return _finetuned_classifier


def is_finetuned_available() -> bool:
    """配置启用且模型目录存在且可加载时返回 True。"""
    clf = get_finetuned_classifier()
    return clf.load()
