import cv2
from itertools import cycle
rotation_cycle = cycle((-30, 30, -60, 60))
import numpy as np

from tracking import Region
from person_detector import unique_owner, _iou


def rotated_view(image, angle):

    h, w = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (w/2, h/2), angle, 1.0
    )

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    nw = int(h*sin + w*cos)
    nh = int(h*cos + w*sin)

    matrix[0, 2] += nw/2 - w/2
    matrix[1, 2] += nh/2 - h/2

    rotated = cv2.warpAffine(image, matrix, (nw, nh))

    transform = np.vstack([matrix, [0, 0, 1]])

    return rotated, np.linalg.inv(transform)


def screen_views(image):

    yield image, np.eye(3)

    for angle in (next(rotation_cycle),):
        yield rotated_view(image, angle)


def map_box(box, inverse, width, height, padding=0.15):

    x, y, w, h = map(float, box)

    points = np.array([[
        [x, y],
        [x+w, y],
        [x+w, y+h],
        [x, y+h]
    ]], dtype=np.float32)

    mapped = cv2.perspectiveTransform(
        points, inverse.astype(np.float32)
    )[0]

    x1, y1 = mapped.min(axis=0)
    x2, y2 = mapped.max(axis=0)

    p = max(x2-x1, y2-y1) * padding

    return (
        max(0, int(x1-p)),
        max(0, int(y1-p)),
        min(width, int(x2+p)),
        min(height, int(y2+p))
    )


def add_unique(regions, region):

    if region.box[2] <= region.box[0]:
        return

    if region.box[3] <= region.box[1]:
        return

    for old in regions:

        if old.kind == region.kind:
            if _iou(old.box, region.box) > 0.35:
                return

    regions.append(region)


def analyze_displays(
    frame, sensitive, sensitive_raw, screens,
    detector, unsafe_classes
):

    all_sensitive = list(sensitive)
    selected_faces = []

    for i, (x1, y1, x2, y2) in enumerate(screens):

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        height, width = crop.shape[:2]

        found_sensitive = any(
            unique_owner(box, screens, 0.65) == i
            for box in sensitive_raw
        )

        faces = []

        for view, inverse in screen_views(crop):

            detections = detector.detect(view)

            for detection in detections:

                kind = detection["class"]
                score = detection["score"]

                if kind in unsafe_classes:

                    threshold = (
                        0.25 if kind == "MALE_GENITALIA_EXPOSED"
                        else 0.40
                    )

                    if score < threshold:
                        continue

                    box = map_box(
                        detection["box"],
                        inverse,
                        width,
                        height
                    )

                    a, b, c, d = box

                    if c <= a or d <= b:
                        continue

                    add_unique(
                        all_sensitive,
                        Region(kind, (
                            x1+a, y1+b, x1+c, y1+d
                        ))
                    )

                    found_sensitive = True

                elif kind in {"FACE_MALE", "FACE_FEMALE"}:

                    if score < 0.25:
                        continue

                    box = map_box(
                        detection["box"],
                        inverse,
                        width,
                        height,
                        padding=0.25
                    )

                    a, b, c, d = box

                    add_unique(
                        faces,
                        Region("FACE", (
                            x1+a, y1+b, x1+c, y1+d
                        ))
                    )

            if found_sensitive and faces:
                break

        if found_sensitive and len(faces) == 1:
            selected_faces.append(faces[0])

    return all_sensitive, selected_faces

