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


UNSAFE_CLASSES = {
    "FEMALE_BREAST_EXPOSED", "MALE_GENITALIA_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED"
}
IDENTITY_PROTECTION = True
CLASSIFIER_THRESHOLD = 0.65
DELAY = 1.0
LOOKBACK = 0.6


def locate(detections, width, height):
    sensitive = []
    faces = []
    for d in detections:
        kind, score = d["class"], d["score"]
        if kind in UNSAFE_CLASSES:
            threshold = 0.25 if kind == "MALE_GENITALIA_EXPOSED" else 0.50
            if score >= threshold:
                box = padded_box(d["box"], width, height)
                if box:
                    sensitive.append(Region(kind, box))
        elif kind in {"FACE_MALE", "FACE_FEMALE"} and score >= 0.30:
            box = padded_box(d["box"], width, height, 0.25)
            if box:
                faces.append((d["box"], Region("FACE", box)))

    if not IDENTITY_PROTECTION:
        return sensitive, len(sensitive)

    # This is provisional spatial association, not person recognition.
    selected = set()
    for region in sensitive:
        sx1,sy1,sx2,sy2 = region.box
        sx,sy = (sx1+sx2)/2,(sy1+sy2)/2
        candidates=[]
        for i,(face_box,face) in enumerate(faces):
            x,y,w,h=map(int,face_box)
            dx,dy=abs(sx-x-w/2),sy-y-h/2
            if dx>max(w*1.75,(sx2-sx1)*0.7) or not -h*0.3<=dy<=h*7:
                continue
            candidates.append((((dx*1.5)**2+dy**2)**0.5,i))
        candidates.sort()
        if candidates and (len(candidates)==1 or candidates[1][0]>candidates[0][0]*1.2):
            selected.add(candidates[0][1])
    return sensitive+[faces[i][1] for i in sorted(selected)],len(sensitive)


def main():
    print("Loading AI models...")
    ort.preload_dlls(directory="")
    detector=NudeDetector(model_path="640m.onnx",inference_resolution=640)
    detector.onnx_session.set_providers(["CUDAExecutionProvider","CPUExecutionProvider"])
    print("Detector providers:",detector.onnx_session.get_providers())
    classifier=NSFWClassifier()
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
            regions,count=locate(detections,frame.shape[1],frame.shape[0])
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
                         f"NSFW: {score:.1%} | Recovered: {broadcast.recovered} | "
                         f"Unresolved: {broadcast.unresolved} | Dropped: {broadcast.dropped}",
                    fg="#ff5555" if unsafe else "#55dd88")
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
