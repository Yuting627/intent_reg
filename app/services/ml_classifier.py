"""Embedding + 机器学习分类：训练 embedding、聚类/分类模型，预测"""
from pathlib import Path
from typing import Optional

import numpy as np
from app.core.config import get_settings


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _model_dir() -> Path:
    base = _project_root()
    p = base / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


class EmbeddingClassifier:
    """使用 sentence-transformers 做 embedding，支持分类器 / 聚类 / 意图中心匹配"""

    def __init__(self):
        self._encoder = None
        self._classifier = None
        self._label_encoder = None
        self._cluster = None
        self._centroids = None  # (n_intents, dim)，已 L2 归一化
        self._use_cluster = False
        self._use_centroid = False
        self._loaded = False

    def _get_encoder(self):
        if self._encoder is not None:
            return self._encoder
        # 使用项目内缓存目录，避免主目录 .cache 权限问题
        cache_dir = _project_root() / ".cache" / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)
        import os
        if "HF_HOME" not in os.environ:
            os.environ["HF_HOME"] = str(cache_dir)
        if "TRANSFORMERS_CACHE" not in os.environ:
            os.environ["TRANSFORMERS_CACHE"] = str(cache_dir)
        if "HF_HUB_CACHE" not in os.environ:
            os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
        if "TORCH_HOME" not in os.environ:
            os.environ["TORCH_HOME"] = str(_project_root() / ".cache" / "torch")
        settings = get_settings()
        try:
            from sentence_transformers import SentenceTransformer
            model_name = settings.ml.embedding_model
            self._encoder = SentenceTransformer(model_name)
        except Exception as e:
            raise RuntimeError(f"加载 embedding 模型失败: {e}") from e
        return self._encoder

    def encode(self, texts: list[str]) -> np.ndarray:
        """批量文本转向量"""
        if not texts:
            return np.array([]).reshape(0, 0)
        enc = self._get_encoder()
        return np.array(enc.encode(texts, show_progress_bar=False))

    def train_classifier(self, texts: list[str], labels: list[str]) -> dict:
        """
        用 (texts, labels) 训练分类器并保存。
        返回 {"path": model_path, "classes": list}。
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder
        import joblib

        if len(texts) != len(labels) or not texts:
            return {"error": "texts 与 labels 数量需一致且非空"}
        X = self.encode(texts)
        le = LabelEncoder()
        y = le.fit_transform(labels)
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X, y)
        d = _model_dir()
        settings = get_settings()
        joblib.dump(clf, d / "classifier.pkl")
        joblib.dump(le, d / "labels.pkl")
        np.save(d / "embeddings.npy", X)
        self._classifier = clf
        self._label_encoder = le
        self._loaded = True
        self._use_cluster = False
        return {"path": str(d), "classes": le.classes_.tolist()}

    def train_centroid(self, texts: list[str], labels: list[str]) -> dict:
        """
        意图中心匹配：用 Embedding（与分类器同模型，默认 paraphrase-multilingual-MiniLM-L12-v2）
        按意图对样本求平均得到中心向量，L2 归一化后保存；预测时余弦相似度 + 阈值判未知意图。
        返回 {"path": model_path, "classes": list}。
        """
        from sklearn.preprocessing import LabelEncoder
        import joblib

        if len(texts) != len(labels) or not texts:
            return {"error": "texts 与 labels 数量需一致且非空"}
        X = self.encode(texts)
        le = LabelEncoder()
        y = le.fit_transform(labels)
        n_classes = len(le.classes_)
        dim = X.shape[1]
        centroids = np.zeros((n_classes, dim), dtype=np.float64)
        for k in range(n_classes):
            mask = y == k
            if mask.sum() > 0:
                centroids[k] = X[mask].mean(axis=0)
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        centroids = centroids / norms
        d = _model_dir()
        settings = get_settings()
        centroid_path = getattr(settings.ml, "centroid_path", "models/centroids.npy")
        if not Path(centroid_path).is_absolute():
            centroid_path = str(_project_root() / centroid_path)
        np.save(centroid_path, centroids)
        joblib.dump(le, d / "labels.pkl")
        np.save(d / "embeddings.npy", X)
        self._centroids = centroids
        self._label_encoder = le
        self._classifier = None
        self._cluster = None
        self._use_cluster = False
        self._use_centroid = True
        self._loaded = True
        return {"path": str(d), "classes": le.classes_.tolist()}

    def train_cluster(self, texts: list[str], n_clusters: int = 5) -> dict:
        """
        用 texts 训练聚类并保存。标签为 cluster_0, cluster_1, ...
        返回 {"path": model_path, "n_clusters": n_clusters}。
        """
        from sklearn.cluster import KMeans
        import joblib

        if not texts or n_clusters < 1:
            return {"error": "texts 非空且 n_clusters >= 1"}
        X = self.encode(texts)
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        km.fit(X)
        d = _model_dir()
        joblib.dump(km, d / "cluster.pkl")
        np.save(d / "embeddings.npy", X)
        self._cluster = km
        self._loaded = True
        self._use_cluster = True
        return {"path": str(d), "n_clusters": n_clusters}

    def load_models(self) -> bool:
        """从配置路径加载已保存的分类器、聚类或意图中心"""
        d = _model_dir()
        settings = get_settings()
        import joblib

        use_centroid = getattr(settings.ml, "use_centroid", False)
        centroid_path = getattr(settings.ml, "centroid_path", "models/centroids.npy")
        if not Path(centroid_path).is_absolute():
            centroid_path = d / Path(centroid_path).name
        else:
            centroid_path = Path(centroid_path)
        labels_path = d / "labels.pkl"
        classifier_path = d / "classifier.pkl"
        cluster_path = d / "cluster.pkl"

        if use_centroid and centroid_path.exists() and labels_path.exists():
            self._centroids = np.load(centroid_path)
            self._label_encoder = joblib.load(labels_path)
            self._classifier = None
            self._cluster = None
            self._use_cluster = False
            self._use_centroid = True
            self._loaded = True
            return True
        if classifier_path.exists() and labels_path.exists():
            self._classifier = joblib.load(classifier_path)
            self._label_encoder = joblib.load(labels_path)
            self._centroids = None
            self._use_centroid = False
            self._use_cluster = False
            self._loaded = True
            return True
        if cluster_path.exists():
            self._cluster = joblib.load(cluster_path)
            self._use_cluster = True
            self._centroids = None
            self._use_centroid = False
            self._loaded = True
            return True
        return False

    def predict(self, text: str) -> Optional[tuple[str, float]]:
        """
        预测单条文本的意图。
        返回 (intent, confidence)。意图中心模式下相似度低于阈值返回 (未知意图, score)。
        """
        if not self._loaded and not self.load_models():
            return None
        X = self.encode([text])
        if X.shape[0] == 0:
            return None

        if self._use_centroid and self._centroids is not None and self._label_encoder is not None:
            # 用户向量 L2 归一化后与意图中心做点积 = 余弦相似度
            q = X[0]
            norm_q = np.linalg.norm(q)
            if norm_q < 1e-12:
                return ("未知意图", 0.0)
            q = q / norm_q
            sims = np.dot(self._centroids, q)
            idx = int(np.argmax(sims))
            score = float(sims[idx])
            settings = get_settings()
            threshold = getattr(settings.ml, "centroid_threshold", 0.5)
            if score < threshold:
                return ("未知意图", score)
            intent = self._label_encoder.classes_[idx]
            return (intent, score)
        if self._use_cluster and self._cluster is not None:
            label_id = self._cluster.predict(X)[0]
            intent = f"cluster_{label_id}"
            # 用到最近质心距离转成 0~1 的置信度
            dist = np.linalg.norm(X - self._cluster.cluster_centers_[label_id])
            max_d = np.max(np.linalg.norm(self._cluster.cluster_centers_, axis=1)) or 1e-6
            confidence = float(max(0, 1 - dist / (max_d * 2)))
            return (intent, min(1.0, confidence))
        else:
            if self._classifier is None or self._label_encoder is None:
                return None
            probs = self._classifier.predict_proba(X)[0]
            idx = int(np.argmax(probs))
            intent = self._label_encoder.classes_[idx]
            confidence = float(probs[idx])
            settings = get_settings()
            if confidence < settings.ml.min_confidence:
                return None
            return (intent, confidence)


_embedding_classifier: Optional[EmbeddingClassifier] = None


def get_embedding_classifier() -> EmbeddingClassifier:
    global _embedding_classifier
    if _embedding_classifier is None:
        _embedding_classifier = EmbeddingClassifier()
    return _embedding_classifier
