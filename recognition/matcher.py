from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import numpy as np

from recognition.database import FaceDatabase


@dataclass
class MatchResult:


    name: str
    score: float
    matched: bool


class FaceMatcher:


    def __init__(
        self,
        threshold: float = 0.45,
        strategy: Literal["max", "centroid"] = "max",
    ):
        self.threshold = threshold
        self.strategy = strategy
        self._gallery_embeddings = np.empty((0, 512), dtype=np.float32)
        self._gallery_labels: List[str] = []

    def fit(self, database: FaceDatabase) -> None:

        if self.strategy == "centroid":
            if not database.centroids:
                self._gallery_embeddings = np.empty((0, 512), dtype=np.float32)
                self._gallery_labels = []
                return
            labels = sorted(database.centroids.keys())
            self._gallery_labels = labels
            self._gallery_embeddings = np.stack(
                [database.centroids[lbl] for lbl in labels], axis=0
            ).astype(np.float32)
        else:
            if len(database.labels) == 0:
                self._gallery_embeddings = np.empty((0, 512), dtype=np.float32)
                self._gallery_labels = []
                return
            self._gallery_embeddings = database.embeddings.astype(np.float32)
            self._gallery_labels = list(database.labels)

    def fit_arrays(
        self, embeddings: np.ndarray, labels: List[str]
    ) -> None:

        if len(labels) == 0 or embeddings.size == 0:
            self._gallery_embeddings = np.empty((0, 512), dtype=np.float32)
            self._gallery_labels = []
            return
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._gallery_embeddings = (embeddings / norms).astype(np.float32)
        self._gallery_labels = list(labels)

    def match(
        self,
        embedding: Optional[np.ndarray],
        threshold: Optional[float] = None,
    ) -> MatchResult:


        thresh = self.threshold if threshold is None else threshold
        if (
            embedding is None
            or len(self._gallery_labels) == 0
            or self._gallery_embeddings.shape[0] == 0
        ):
            return MatchResult(name="Unknown", score=0.0, matched=False)

        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(emb)
        if norm == 0:
            return MatchResult(name="Unknown", score=0.0, matched=False)
        emb = emb / norm

                                                                          
        similarities = self._gallery_embeddings @ emb
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        if best_score >= thresh:
            return MatchResult(
                name=self._gallery_labels[best_idx],
                score=best_score,
                matched=True,
            )

        return MatchResult(name="Unknown", score=best_score, matched=False)

    def match_scores_by_student(
        self, embedding: Optional[np.ndarray]
    ) -> Dict[str, float]:

        if (
            embedding is None
            or len(self._gallery_labels) == 0
            or self._gallery_embeddings.shape[0] == 0
        ):
            return {}

        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(emb)
        if norm == 0:
            return {}
        emb = emb / norm

        similarities = self._gallery_embeddings @ emb
        scores: Dict[str, float] = {}
        for label, sim in zip(self._gallery_labels, similarities):
            val = float(sim)
            if label not in scores or val > scores[label]:
                scores[label] = val
        return scores
