from collections import deque
import time
import cv2
import numpy as np


class BroadcastBuffer:

    def __init__(self, delay=2.0, lookback=0.6):
        self.delay = delay
        self.lookback = lookback
        self.frames = deque(maxlen=180)
        self.history = deque(maxlen=60)
        self.last_output = None
        self.unresolved = 0

    def clear(self):
        self.frames.clear()
        self.history.clear()
        self.last_output = None

    def interpolate(self, before, after, timestamp):

        duration = after["timestamp"] - before["timestamp"]

        if duration <= 0:
            return before["boxes"]

        ratio = (timestamp - before["timestamp"]) / duration

        results = []
        used = set()

        for a in before["boxes"]:

            ax = (a[0] + a[2]) / 2
            ay = (a[1] + a[3]) / 2

            best = None
            best_distance = float("inf")

            for i, b in enumerate(after["boxes"]):

                if i in used:
                    continue

                bx = (b[0] + b[2]) / 2
                by = (b[1] + b[3]) / 2

                distance = ((ax-bx)**2 + (ay-by)**2)**0.5

                scale = max(
                    a[2]-a[0], a[3]-a[1],
                    b[2]-b[0], b[3]-b[1], 1
                )

                if distance > scale * 2:
                    continue

                if distance < best_distance:
                    best_distance = distance
                    best = i

            if best is not None:

                b = after["boxes"][best]
                used.add(best)

                results.append(tuple(
                    int(x + (y-x)*ratio)
                    for x, y in zip(a, b)
                ))

        return results

    def project(self, source, target):

        height, width = target["frame"].shape[:2]
        scale_x = 320 / width
        scale_y = 180 / height

        results = []

        for x1, y1, x2, y2 in source["boxes"]:

            mask = np.zeros((180, 320), dtype=np.uint8)

            cv2.rectangle(
                mask,
                (int(x1*scale_x), int(y1*scale_y)),
                (int(x2*scale_x), int(y2*scale_y)),
                255, -1
            )

            points = cv2.goodFeaturesToTrack(
                source["gray"],
                maxCorners=30,
                qualityLevel=0.01,
                minDistance=3,
                mask=mask
            )

            if points is None or len(points) < 3:
                continue

            try:
                moved, valid, _ = cv2.calcOpticalFlowPyrLK(
                    source["gray"],
                    target["gray"],
                    points,
                    None
                )

                if moved is None:
                    continue

                good = valid.ravel() == 1

                if good.sum() < 3:
                    continue

                shift = np.median(
                    moved[good] - points[good], axis=0
                ).ravel()

                dx = int(shift[0] / scale_x)
                dy = int(shift[1] / scale_y)

                results.append((
                    x1+dx, y1+dy,
                    x2+dx, y2+dy
                ))

            except cv2.error:
                continue

        return results

    def censor(self, frame, boxes, predicted=False):

        output = frame.copy()
        height, width = frame.shape[:2]

        for x1, y1, x2, y2 in boxes:

            padding = int(
                max(x2-x1, y2-y1) * 0.15
            ) if predicted else 0

            x1 = max(0, x1-padding)
            y1 = max(0, y1-padding)
            x2 = min(width, x2+padding)
            y2 = min(height, y2+padding)

            region = output[y1:y2, x1:x2]

            if region.size == 0:
                continue

            small = cv2.resize(
                region, (2, 2),
                interpolation=cv2.INTER_AREA
            )

            output[y1:y2, x1:x2] = cv2.resize(
                small,
                (x2-x1, y2-y1),
                interpolation=cv2.INTER_NEAREST
            )

        return output

    def push(self, frame, timestamp, unsafe,
             fallback=False, regions=(), error=False):

        gray = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            (320, 180)
        )

        self.frames.append({
            "frame": frame.copy(),
            "gray": gray,
            "timestamp": timestamp,
            "unsafe": unsafe,
            "error": error,
            "boxes": [tuple(r[1:]) for r in regions]
        })

        cutoff = time.monotonic() - self.delay

        while self.frames and self.frames[0]["timestamp"] <= cutoff:

            target = self.frames.popleft()
            ts = target["timestamp"]

            while self.history and ts-self.history[0]["timestamp"] > self.lookback:
                self.history.popleft()

            if target["error"]:
                continue

            boxes = target["boxes"]
            predicted = False

            if not boxes:

                before = self.history[-1] if self.history else None

                after = next((
                    f for f in self.frames
                    if f["boxes"]
                    and f["timestamp"]-ts <= self.lookback
                ), None)

                if before and after:
                    boxes = self.interpolate(before, after, ts)

                if not boxes:

                    neighbors = [
                        f for f in (before, after)
                        if f is not None
                    ]

                    if neighbors:

                        source = min(
                            neighbors,
                            key=lambda f: abs(f["timestamp"]-ts)
                        )

                        distance = abs(source["timestamp"]-ts)

                        if target["unsafe"] or distance <= 0.12:
                            boxes = self.project(source, target)

                predicted = bool(boxes)

            if target["unsafe"] and not boxes:
                self.unresolved += 1

            self.last_output = self.censor(
                target["frame"], boxes, predicted
            )

            if target["boxes"]:
                self.history.append({
                    "gray": target["gray"],
                    "timestamp": ts,
                    "boxes": target["boxes"]
                })

        return self.last_output

