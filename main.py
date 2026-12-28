import cv2
import time
import tkinter as tk
from PIL import Image, ImageTk
from nudenet import NudeDetector

print("Loading AI model...")
import onnxruntime as ort

ort.preload_dlls(directory="")

import onnxruntime as ort

ort.preload_dlls(directory="")

detector = NudeDetector(model_path="640m.onnx", inference_resolution=640)

detector.onnx_session.set_providers([
    "CUDAExecutionProvider",
    "CPUExecutionProvider"
])

print("Active providers:", detector.onnx_session.get_providers())

detector.onnx_session.set_providers([
    "CUDAExecutionProvider",
    "CPUExecutionProvider"
])

print("Active providers:", detector.onnx_session.get_providers())

from classifier import NSFWClassifier
classifier = NSFWClassifier()
print('Opening camera...')
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not camera.isOpened():
    raise RuntimeError("Camera unavailable")

UNSAFE_CLASSES = {
    "FEMALE_BREAST_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
}

root = tk.Tk()
root.title("unsafe-unseen")
root.configure(bg="#111111")

tk.Label(
    root, text="unsafe-unseen",
    font=("Arial", 24, "bold"),
    bg="#111111", fg="white"
).pack(pady=15)

container = tk.Frame(root, bg="#111111")
container.pack(padx=15)

raw = tk.Label(container, bg="#111111")
raw.grid(row=0, column=0, padx=5)

output = tk.Label(container, bg="#111111")
output.grid(row=0, column=1, padx=5)

tk.Label(
    container, text="RAW INPUT",
    bg="#111111", fg="white"
).grid(row=1, column=0, pady=10)

tk.Label(
    container, text="PROTECTED OUTPUT (1s DELAY)",
    bg="#111111", fg="white"
).grid(row=1, column=1, pady=10)

status = tk.Label(root, bg="#111111", fg="white")
status.pack(pady=15)

def display(widget, frame):
    frame = cv2.resize(frame, (480, 270))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = ImageTk.PhotoImage(Image.fromarray(frame))
    widget.configure(image=image)
    widget.image = image

held_regions = []
face_regions = []
IDENTITY_PROTECTION = True
from broadcast_buffer import BroadcastBuffer
broadcast = BroadcastBuffer(delay=1.0, lookback=0.4)

def update():
    start = time.perf_counter()
    success, frame = camera.read()
    capture_time = time.monotonic()

    if not success:
        broadcast.clear()
        raw.configure(image="")
        output.configure(image="")
        status.configure(text="Camera unavailable")
        root.after(100, update)
        return

    processed = frame.copy()
    unsafe_now = False
    processing_error = False
    localized_regions = []
    blocked = False
    count = 0

    try:
        inference_start = time.perf_counter()
        detections = detector.detect(frame)
        print([(d['class'], round(d['score'], 2)) for d in detections], flush=True)
        print([(d['class'], round(d['score'], 2)) for d in detections], flush=True)
        latency = (time.perf_counter() - inference_start) * 1000

        height, width = frame.shape[:2]

        for d in detections:
            if d["class"] not in UNSAFE_CLASSES:
                continue

            if d["score"] < (0.25 if d["class"] == "MALE_GENITALIA_EXPOSED" else 0.50):
                continue

            x, y, w, h = map(int, d["box"])
            padding = int(max(w, h) * 0.15)

            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(width, x + w + padding)
            y2 = min(height, y + h + padding)

            region = processed[y1:y2, x1:x2]

            if region.size == 0:
                continue

            small = cv2.resize(region, (2, 2))
            processed[y1:y2, x1:x2] = cv2.resize(
                small, (x2-x1, y2-y1),
                interpolation=cv2.INTER_NEAREST
            )

            held_regions.append((time.monotonic() + 0.4, x1, y1, x2, y2))
            count += 1

        now = time.monotonic()
        held_regions[:] = [r for r in held_regions if r[0] > now]

        pixelated = cv2.resize(
            cv2.resize(frame, (max(1, width // 48), max(1, height // 48))),
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        face_regions[:] = [r for r in face_regions if r[0] > now]

        if IDENTITY_PROTECTION and held_regions:

            faces = [
                d for d in detections
                if d["class"] in {"FACE_MALE", "FACE_FEMALE"}
                and d["score"] >= 0.30
            ]

            current_regions = held_regions[-count:] if count else []

            for _, sx1, sy1, sx2, sy2 in current_regions:

                sx = (sx1 + sx2) / 2
                sy = (sy1 + sy2) / 2

                candidates = []

                for face in faces:
                    x, y, w, h = map(int, face["box"])

                    if w <= 0 or h <= 0:
                        continue

                    fx = x + w / 2
                    fy = y + h / 2

                    dx = abs(sx - fx)
                    dy = sy - fy

                    if dx > max(w * 1.75, (sx2 - sx1) * 0.7):
                        continue

                    if dy < -h * 0.3 or dy > h * 7:
                        continue

                    distance = ((dx * 1.5) ** 2 + dy ** 2) ** 0.5

                    candidates.append((distance, face))

                candidates.sort(key=lambda item: item[0])

                if not candidates:
                    continue

                if len(candidates) > 1:
                    if candidates[1][0] <= candidates[0][0] * 1.2:
                        continue

                x, y, w, h = map(int, candidates[0][1]["box"])
                padding = int(max(w, h) * 0.25)

                face_regions.append((
                    now + 0.4,
                    max(0, x - padding),
                    max(0, y - padding),
                    min(width, x + w + padding),
                    min(height, y + h + padding)
                ))

        else:
            face_regions.clear()

        for _, x1, y1, x2, y2 in held_regions + face_regions:
            processed[y1:y2, x1:x2] = pixelated[y1:y2, x1:x2]

        localized_regions = (held_regions[-count:] if count else []) + [r for r in face_regions if r[0] >= now + 0.399]
        nsfw_score = classifier.predict(frame)

        blocked = nsfw_score >= 0.65 and count == 0
        unsafe_now = count > 0 or nsfw_score >= 0.65

        fps = 1 / max(time.perf_counter() - start, 0.001)

        status.configure(
            text=f"FPS: {fps:.1f} | Inference: {latency:.1f} ms | Regions: {count} | NSFW: {nsfw_score:.1%} | Classifier-only: {blocked}",
            fg="#ff5555" if count else "#55dd88"
        )

    except Exception as error:
        processing_error = True
        unsafe_now = True
        blocked = True
        processed = frame.copy()
        blocked = True
        status.configure(text=str(error), fg="#ff5555")

    display(raw, frame)
    delayed = broadcast.push(frame, capture_time, unsafe_now, blocked, localized_regions, processing_error)
    if delayed is not None:
        display(output, delayed)
    else:
        output.configure(image='', text='Buffering...', fg='white')
    status.configure(text=status.cget('text') + f' | Unresolved: {broadcast.unresolved}')
    root.after(1, update)

def close():
    camera.release()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", close)

print("Starting unsafe-unseen...")
update()
root.mainloop()

















