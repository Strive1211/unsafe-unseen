"""Local YOLOX-S person detector and conservative body-to-region association.

Model: OpenCV Zoo object_detection_yolox_2022nov.onnx (COCO).
Inference uses the existing ONNX Runtime CUDA session configuration.
"""
import numpy as np

SIZE = 640
MODEL = "person_yolox.onnx"
STRIDES = (8, 16, 32)


def _anchors():
    grids, strides = [], []
    for stride in STRIDES:
        y, x = np.indices((SIZE // stride, SIZE // stride))
        grids.append(np.stack((x.ravel(), y.ravel()), axis=1))
        strides.append(np.full((x.size, 1), stride))
    return np.concatenate(grids), np.concatenate(strides)


GRID, STRIDE = _anchors()


def decode_people(output, width, height, scale, threshold=0.40, nms=0.45, class_id=0):
    """Decode the raw YOLOX output; retain class 0 (person), then suppress overlap."""
    rows = np.asarray(output)
    if rows.shape != (1, len(GRID), 85):
        raise ValueError(f"Unexpected YOLOX output: {rows.shape}")
    rows = rows[0]
    scores = rows[:, 4] * rows[:, 5 + class_id]
    valid = np.isfinite(rows).all(axis=1)
    valid &= (scores >= threshold) & (np.argmax(rows[:, 5:], axis=1) == class_id)
    idx = np.flatnonzero(valid)
    if not idx.size:
        return []
    centers = (rows[idx, :2] + GRID[idx]) * STRIDE[idx]
    sizes = np.exp(np.clip(rows[idx, 2:4], -15, 15)) * STRIDE[idx]
    boxes = np.concatenate((centers - sizes/2, centers + sizes/2), axis=1) / scale
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    scores = scores[idx]
    order = np.argsort(-scores)
    kept = []
    for i in order:
        box = tuple(float(x) for x in boxes[i])
        if _area(box) <= 0:
            continue
        if any(_iou(box, old) > nms for old in kept):
            continue
        kept.append(box)
    return [tuple(int(round(v)) for v in box) for box in kept]


def _area(box):
    return max(0, box[2]-box[0]) * max(0, box[3]-box[1])


def _intersection(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]),
                  min(a[2], b[2]), min(a[3], b[3])))


def _iou(a, b):
    inter = _intersection(a, b)
    union = _area(a)+_area(b)-inter
    return inter/union if union else 0.0


def unique_owner(box, people, min_coverage=0.70):
    """Only attribute the region if exactly one detected body contains it."""
    area = _area(box)
    if area <= 0:
        return None
    cx = (box[0]+box[2])/2
    cy = (box[1]+box[3])/2
    candidates = [
        i for i, p in enumerate(people)
        if p[0] <= cx <= p[2] and p[1] <= cy <= p[3]
        and _intersection(box, p)/area >= min_coverage
    ]
    return candidates[0] if len(candidates) == 1 else None


def affected_faces(sensitive_boxes, face_boxes, people):
    """Return face indices with a unique affected owner and only one candidate face."""
    affected = {owner for box in sensitive_boxes
                if (owner := unique_owner(box, people)) is not None}
    candidates = {}
    for i, face in enumerate(face_boxes):
        owner = unique_owner(face, people)
        if owner in affected:
            candidates.setdefault(owner, []).append(i)
    return sorted(indices[0] for indices in candidates.values() if len(indices) == 1)


class PersonDetector:
    def __init__(self, path=MODEL):
        import onnxruntime as ort
        self.session = ort.InferenceSession(
            path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        print("Person detector providers:", self.session.get_providers())

    def predict(self, frame, include_screens=False):
        import cv2
        height, width = frame.shape[:2]
        scale = min(SIZE/width, SIZE/height)
        w, h = max(1, int(width*scale)), max(1, int(height*scale))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.float32)
        canvas[:h, :w] = resized
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None])
        prediction = self.session.run(None, {self.input_name: tensor})[0]
        people = decode_people(prediction, width, height, scale)

        if not include_screens:
            return people

        screens = []

        for class_id in (62, 63, 67):

            candidates = decode_people(
                prediction,
                width,
                height,
                scale,
                threshold=0.25,
                class_id=class_id
            )

            for box in candidates:
                if not any(_iou(box, old) > 0.5 for old in screens):
                    screens.append(box)

        return people, screens

