from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from recognition.Face_engine import FaceEngine
from recognition.database import FaceDatabase
from recognition.liveness import LivenessDetector, LivenessResult
from recognition.matcher import FaceMatcher, MatchResult


@dataclass
class FaceResult:


    bbox: Tuple[int, int, int, int]
    detector_score: float
    liveness: LivenessResult
    match: MatchResult


class RecognitionPipeline:


    def __init__(
        self,
        known_faces_dir: str = "known_faces",
        models_dir: str = "recognition/models",
        cache_path: str = "recognition/embeddings_cache.npz",
        model_name: str = "buffalo_sc",
        detection_size: Tuple[int, int] = (640, 640),
        recognition_threshold: float = 0.45,
        liveness_threshold: float = 0.65,
        match_strategy: str = "max",
    ):
        self.engine = FaceEngine(
            model_name=model_name, detection_size=detection_size
        )
        self.database = FaceDatabase(
            known_faces_dir=known_faces_dir, cache_path=cache_path
        )
        self.liveness = LivenessDetector(
            models_dir=models_dir, threshold=liveness_threshold
        )
        self.matcher = FaceMatcher(
            threshold=recognition_threshold, strategy=match_strategy
        )
        self._initialized = False

    def initialize(self, force_rebuild_db: bool = False) -> None:

        self.engine.load_model()
        self.liveness.load_models()
        self.database.build(self.engine, force_rebuild=force_rebuild_db)
        self.matcher.fit(self.database)
        self._initialized = True

    def process_frame(self, frame: np.ndarray) -> List[FaceResult]:

        if not self._initialized:
            raise RuntimeError("Call initialize() before process_frame().")

        faces = self.engine.detect_faces(frame)
        results: List[FaceResult] = []

        for face in faces:
            bbox_arr = face.bbox.astype(int)
            bbox = (
                int(bbox_arr[0]),
                int(bbox_arr[1]),
                int(bbox_arr[2]),
                int(bbox_arr[3]),
            )
            det_score = float(face.det_score)

            liveness_res = self.liveness.predict(frame, bbox)

            if liveness_res.is_live:
                embedding = self.engine.extract_embedding(face)
                match_res = self.matcher.match(embedding)
            else:
                match_res = MatchResult(name="Spoof", score=0.0, matched=False)

            results.append(
                FaceResult(
                    bbox=bbox,
                    detector_score=det_score,
                    liveness=liveness_res,
                    match=match_res,
                )
            )

        return results

    @staticmethod
    def draw_results(
        frame: np.ndarray, results: List[FaceResult]
    ) -> np.ndarray:

        annotated = frame.copy()

        for res in results:
            x1, y1, x2, y2 = res.bbox
            if not res.liveness.is_live:
                color = (0, 0, 255)                 
                label = f"SPOOF ({res.liveness.score:.2f})"
            elif res.match.matched:
                color = (0, 200, 0)                                   
                label = (
                    f"{res.match.name} "
                    f"({res.match.score:.2f} | Live {res.liveness.score:.2f})"
                )
            else:
                color = (0, 200, 255)                                      
                label = (
                    f"Unknown ({res.match.score:.2f} | "
                    f"Live {res.liveness.score:.2f})"
                )

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            text_y = max(20, y1 - 10)
            cv2.putText(
                annotated,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        return annotated
