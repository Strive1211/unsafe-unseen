import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


class NSFWClassifier:

    def __init__(self):
        ort.preload_dlls(directory="")

        self.session = ort.InferenceSession(
            "classifier.onnx",
            providers=[
                "CUDAExecutionProvider",
                "CPUExecutionProvider"
            ]
        )

        self.input_name = self.session.get_inputs()[0].name

        print(
            "Classifier providers:",
            self.session.get_providers()
        )

    def predict(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(rgb).resize(
            (224, 224),
            Image.Resampling.BILINEAR
        )

        image = np.asarray(image, dtype=np.float32)
        image = (image / 255.0 - 0.5) / 0.5
        image = image.transpose(2, 0, 1)[None, ...]

        logits = self.session.run(
            None,
            {self.input_name: image}
        )[0][0]

        if logits.size != 2 or not np.isfinite(logits).all():
            raise RuntimeError("Invalid classifier output")

        probabilities = np.exp(logits - np.max(logits))
        probabilities /= probabilities.sum()

        return float(probabilities[1])
