import cv2
import numpy as np
import onnxruntime as ort


class NSFWClassifier:

    def __init__(self):

        self.session = ort.InferenceSession(
            "safety_xs.onnx",
            providers=[
                "CUDAExecutionProvider",
                "CPUExecutionProvider"
            ]
        )

        self.input_name = self.session.get_inputs()[0].name

        print("Classifier providers:", self.session.get_providers())

    def predict(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = cv2.resize(rgb, (224, 224))

        image = image.astype(np.float32)
        image = image.transpose(2, 0, 1)[None, ...]

        probabilities = self.session.run(
            None,
            {self.input_name: image}
        )[0][0]

        if probabilities.size != 3 or not np.isfinite(probabilities).all():
            raise RuntimeError("Invalid classifier output")

        return float(probabilities[1])
