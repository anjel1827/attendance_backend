
import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceEngine:

    def __init__(
        self,
        model_name="buffalo_sc",
        detection_size=(640, 640)                                         
    ):
        self.model_name = model_name
        self.detection_size = detection_size
        self.model = None

    def load_model(self):


        print("Loading InsightFace model...")

        self.model = FaceAnalysis(
            name=self.model_name,
            providers=["CPUExecutionProvider"]
        )

        self.model.prepare(
            ctx_id=-1,
            det_size=self.detection_size
        )

        print("Face recognition engine loaded successfully.")

    def detect_faces(self, frame):


        if self.model is None:
            raise RuntimeError("Load the model first.")

        return self.model.get(frame)

    def extract_embedding(self, face):


        embedding = face.normed_embedding

        if embedding is None:
            return None

        return np.asarray(
            embedding,
            dtype=np.float32
        )

    def process_frame(self, frame):


        faces = self.detect_faces(frame)

        results = []

        for face in faces:

            embedding = self.extract_embedding(face)

            if embedding is None:
                continue

            results.append({
                "bbox": face.bbox.astype(int),
                "landmarks": face.kps,
                "embedding": embedding,
                "detector_score": float(face.det_score)
            })

        return results
