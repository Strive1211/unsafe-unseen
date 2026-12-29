import time
from collections import deque
import tkinter as tk

import cv2
import onnxruntime as ort
from PIL import Image, ImageTk
from nudenet import NudeDetector

from broadcast_buffer import BroadcastBuffer
from classifier import NSFWClassifier
from tracking import Region, padded_box
from person_detector import PersonDetector, affected_faces


UNSAFE_CLASSES = {
    "FEMALE_BREAST_EXPOSED", "MALE_GENITALIA_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED"
}
IDENTITY_PROTECTION = True
CLASSIFIER_THRESHOLD = 0.65
DELAY = 1.0
LOOKBACK = 0.6


def locate(detections, frame, person_detector):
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

    def update():
        success,frame=camera.read()
        capture_time=time.monotonic()
        if not success:
            broadcast.clear()
            completed.clear()
            for widget in (raw,output):
                widget.configure(image="",text="Camera unavailable")
                widget.image=None
            status.configure(text="Camera unavailable",fg="#ff5555")
            root.after(100,update)
            return
        regions=[]
        count=0
        unsafe=True
        error=False
        try:
            start=time.perf_counter()
            detections=detector.detect(frame)
            regions,count,face_count,people=locate(detections,frame,person_detector)
            score=classifier.predict(frame)
            latency=(time.perf_counter()-start)*1000
            unsafe=count>0 or score>=CLASSIFIER_THRESHOLD
        except Exception as exc:
            error=True
            status.configure(text=f"Inference error: {exc}",fg="#ff5555")
        try:
            delayed=broadcast.push(frame,capture_time,unsafe,regions,error)
            display(raw,frame)
            if delayed is not None:
                display(output,delayed)
            else:
                output.configure(image="",text="Buffering...",fg="white")
            completed.append(time.monotonic())
            fps=(len(completed)-1)/max(completed[-1]-completed[0],1e-6)
            if not error:
                status.configure(
                    text=f"FPS: {fps:.1f} | AI: {latency:.1f} ms | Regions: {count} | "
                         f"Faces: {face_count} | People: {people} | NSFW: {score:.1%} | Recovered: {broadcast.recovered} | "
                         f"Unresolved: {broadcast.unresolved} | Dropped: {broadcast.dropped}",
                    fg="#ff5555" if unsafe or people=="error" else "#55dd88")
        except Exception as exc:
            status.configure(text=f"Output error: {exc}",fg="#ff5555")
        root.after(1,update)

    def close():
        camera.release()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW",close)
    update()
    root.mainloop()


if __name__=="__main__":
    main()
