import time
import threading
import sys
import queue
from collections import deque
import tkinter as tk

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageTk
from nudenet import NudeDetector

from broadcast_buffer import BroadcastBuffer
from classifier import NSFWClassifier
from tracking import Region, padded_box
from person_detector import PersonDetector, affected_faces
from screen_identity import analyze_displays


UNSAFE_CLASSES = {
    "FEMALE_BREAST_EXPOSED", "MALE_GENITALIA_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED"
}
IDENTITY_PROTECTION = True
SCREEN_TEST_MODE = True
CLASSIFIER_THRESHOLD = 0.65
DELAY = 1.0
LOOKBACK = 0.6


def locate(detections, frame, person_detector, detector):
    height, width = frame.shape[:2]
    sensitive, sensitive_raw = [], []
    faces, faces_raw = [], []

    for detection in detections:
        kind, score = detection["class"], detection["score"]
        if kind in UNSAFE_CLASSES:
            threshold = 0.25 if kind == "MALE_GENITALIA_EXPOSED" else 0.50
            if score >= threshold:
                raw_box = padded_box(detection["box"], width, height, 0)
                box = padded_box(detection["box"], width, height)
                if raw_box and box:
                    sensitive_raw.append(raw_box)
                    sensitive.append(Region(kind, box))
        elif kind in {"FACE_MALE", "FACE_FEMALE"} and score >= 0.30:
            raw_box = padded_box(detection["box"], width, height, 0)
            box = padded_box(detection["box"], width, height, 0.25)
            if raw_box and box:
                faces_raw.append(raw_box)
                faces.append(Region("FACE", box))

    if SCREEN_TEST_MODE:

        if not person_detector:
            return sensitive, len(sensitive), 0, "idle"

        people, screens = person_detector.predict(
            frame, include_screens=True
        )

        sensitive, selected = analyze_displays(
            frame,
            sensitive,
            sensitive_raw,
            screens,
            detector,
            UNSAFE_CLASSES
        )

        return (
            sensitive + selected,
            len(sensitive),
            len(selected),
            f"Screens: {len(screens)}"
        )

    # Avoid third-model inference when it cannot change the output.
    if not person_detector or not sensitive or not faces:
        return sensitive, len(sensitive), 0, "idle"

    try:
        people = person_detector.predict(frame)
    except Exception as exc:
        # Do not lose the existing localized censored regions if person detection fails.
        print("Person detector error:", exc)
        return sensitive, len(sensitive), 0, "error"

    selected = affected_faces(sensitive_raw, faces_raw, people)
    return sensitive + [faces[i] for i in selected], len(sensitive), len(selected), str(len(people))


def main():
    print("Loading AI models...")
    ort.preload_dlls(directory="")
    detector=NudeDetector(model_path="640m.onnx",inference_resolution=640)
    detector.onnx_session.set_providers(["CUDAExecutionProvider","CPUExecutionProvider"])
    print("Detector providers:",detector.onnx_session.get_providers())
    classifier=NSFWClassifier()
    person_detector=PersonDetector() if IDENTITY_PROTECTION else None
    camera=cv2.VideoCapture(0,cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Camera unavailable")

    virtual_cam = None
    virtual_blank = None

    if "--virtual-camera" in sys.argv:
        try:
            import pyvirtualcam

            virtual_blank = np.zeros((720, 1280, 3), dtype=np.uint8)
            virtual_cam = pyvirtualcam.Camera(
                width=1280, height=720, fps=30,
                fmt=pyvirtualcam.PixelFormat.BGR, backend="obs"
            )
            virtual_cam.send(virtual_blank)
            print("Virtual camera active:", virtual_cam.device)
        except Exception:
            camera.release()
            if virtual_cam is not None:
                virtual_cam.close()
            raise

    def send_virtual(frame=None):
        """Publish delayed output only; use a blank frame during buffering."""
        nonlocal virtual_cam
        if virtual_cam is None:
            return
        if frame is None:
            frame = virtual_blank
        if frame.shape[:2] != (720, 1280):
            frame = cv2.resize(frame, (1280, 720))
        try:
            virtual_cam.send(np.ascontiguousarray(frame))
        except Exception as exc:
            print("Virtual camera stopped:", exc)
            try:
                virtual_cam.close()
            finally:
                virtual_cam = None

    broadcast=BroadcastBuffer(delay=DELAY,lookback=LOOKBACK)
    root=tk.Tk()
    root.title("unsafe-unseen")
    root.configure(bg="#111111")
    tk.Label(root,text="unsafe-unseen",font=("Arial",24,"bold"),
             bg="#111111",fg="white").pack(pady=15)
    container=tk.Frame(root,bg="#111111")
    container.pack(padx=15)
    raw=tk.Label(container,bg="#111111",fg="white")
    output=tk.Label(container,bg="#111111",fg="white")
    raw.grid(row=0,column=0,padx=5)
    output.grid(row=0,column=1,padx=5)
    for col,label in enumerate(["RAW INPUT",f"PROTECTED OUTPUT ({DELAY:g}s DELAY)"]):
        tk.Label(container,text=label,bg="#111111",fg="white").grid(row=1,column=col,pady=10)
    status=tk.Label(root,bg="#111111",fg="white")
    status.pack(pady=15)
    completed=deque(maxlen=30)

    def display(widget,frame):
        preview=cv2.resize(frame,(480,270))
        image=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(preview,cv2.COLOR_BGR2RGB)))
        widget.configure(image=image,text="")
        widget.image=image

    jobs = queue.Queue(maxsize=1)
    results = queue.Queue()
    stop = threading.Event()

    capture_times = deque(maxlen=30)
    analysis_times = deque(maxlen=30)
    output_times = deque(maxlen=30)

    latest_report = None
    late_results = 0

    def rate(history):

        if len(history) < 2:
            return 0.0

        return (len(history)-1) / max(
            history[-1]-history[0], 0.001
        )

    def inference_worker():

        while not stop.is_set():

            try:
                stamp, frame = jobs.get(timeout=0.1)
            except queue.Empty:
                continue

            regions = []
            count = 0
            face_count = 0
            unsafe = True
            error = False
            score = 0.0
            latency = 0.0

            try:
                start = time.perf_counter()

                detections = detector.detect(frame)

                regions, count, face_count, people = locate(
                    detections, frame, person_detector, detector
                )

                score = classifier.predict(frame)

                unsafe = count > 0 or score >= CLASSIFIER_THRESHOLD

                latency = (time.perf_counter()-start)*1000

            except Exception as exc:
                print("Inference error:", exc)
                error = True

            results.put((
                stamp, regions, unsafe, error,
                count, face_count, score, latency,
                time.monotonic()
            ))

    worker = threading.Thread(
        target=inference_worker,
        daemon=True
    )

    worker.start()

    def update():

        nonlocal latest_report, late_results

        success, frame = camera.read()
        timestamp = time.monotonic()

        if not success:

            broadcast.clear()
            send_virtual()

            raw.configure(image="", text="Camera unavailable")
            output.configure(image="", text="Camera unavailable")

            root.after(100, update)
            return

        capture_times.append(timestamp)

        broadcast.submit_frame(frame, timestamp)

        try:
            jobs.put_nowait((timestamp, frame.copy()))

        except queue.Full:

            try:
                jobs.get_nowait()
            except queue.Empty:
                pass

            try:
                jobs.put_nowait((timestamp, frame.copy()))
            except queue.Full:
                pass

        while True:

            try:
                report = results.get_nowait()
            except queue.Empty:
                break

            stamp, regions, unsafe, error = report[:4]

            accepted = broadcast.submit_analysis(
                stamp, regions, unsafe, error
            )

            if not accepted:
                late_results += 1

            analysis_times.append(report[-1])
            latest_report = report

        delayed, released = broadcast.release_ready()
        send_virtual(delayed)

        display(raw, frame)

        if delayed is not None:

            if released:
                display(output, delayed)
                output_times.append(time.monotonic())

        else:

            output.configure(
                image="", text="Buffering...", fg="white"
            )

        details = ""

        if latest_report is not None:

            count = latest_report[4]
            faces = latest_report[5]
            score = latest_report[6]
            latency = latest_report[7]

            details = (
                f"\nAI latency: {latency:.1f} ms | "
                f"Regions: {count} | Faces: {faces} | "
                f"NSFW: {score:.1%}"
            )

        status.configure(
            text=(
                f"Capture: {rate(capture_times):.1f} FPS | "
                f"Output: {rate(output_times):.1f} FPS | "
                f"AI: {rate(analysis_times):.1f} FPS"
                + details
                + f"\nRecovered: {broadcast.recovered} | "
                + f"Unresolved: {broadcast.unresolved} | "
                + f"Late results: {late_results}"
            ),
            fg="#55dd88"
        )

        root.after(1, update)

    def close():

        stop.set()
        camera.release()
        worker.join(timeout=2)
        try:
            if virtual_cam is not None:
                send_virtual()
                if virtual_cam is not None:
                    virtual_cam.close()
        finally:
            root.destroy()

    root.protocol("WM_DELETE_WINDOW",close)
    update()
    root.mainloop()


if __name__=="__main__":
    main()




