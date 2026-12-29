"""One-second delayed regional unified mosaic, with independent track recovery."""
from collections import deque
import time
import cv2
import numpy as np
from tracking import Region, TrackMatcher, interpolate, missing_anchors


class BroadcastBuffer:
    def __init__(self, delay=1.0, lookback=0.6):
        if not 0 < lookback <= delay:
            raise ValueError("lookback must not exceed delay")
        self.delay = delay
        self.lookback = lookback
        self.frames = deque(maxlen=180)
        self.history = deque(maxlen=180)
        self.matcher = TrackMatcher(ttl=max(lookback, delay))
        self.last_output = None
        self.unresolved = 0
        self.recovered = 0
        self.dropped = 0

    def clear(self):
        self.frames.clear()
        self.history.clear()
        self.matcher.clear()
        self.last_output = None

    @staticmethod
    def project(source, target, track_id):
        """Estimate translation only when forward/backward flow agrees."""
        region = source["tracks"][track_id]
        x1,y1,x2,y2 = region.box
        h,w = target["frame"].shape[:2]
        sx,sy = 320/w,180/h
        mask = np.zeros((180,320), dtype=np.uint8)
        cv2.rectangle(mask, (int(x1*sx),int(y1*sy)),
                      (int(x2*sx),int(y2*sy)),255,-1)
        try:
            points = cv2.goodFeaturesToTrack(source["gray"], 40, 0.01, 3,
                                             mask=mask)
            if points is None or len(points)<4:
                return None
            moved, valid, _ = cv2.calcOpticalFlowPyrLK(
                source["gray"], target["gray"], points, None)
            if moved is None or valid is None:
                return None
            back, valid_back, _ = cv2.calcOpticalFlowPyrLK(
                target["gray"], source["gray"], moved, None)
            if back is None or valid_back is None:
                return None
            roundtrip = np.linalg.norm((back-points).reshape(-1,2),axis=1)
            good = ((valid.ravel()==1) & (valid_back.ravel()==1) &
                    (roundtrip<1.5) & np.isfinite(roundtrip))
            if good.sum()<4 or good.mean()<0.4:
                return None
            delta = (moved-points).reshape(-1,2)[good]
            shift = np.median(delta,axis=0)
            if not np.isfinite(shift).all():
                return None
            dx,dy = round(shift[0]/sx),round(shift[1]/sy)
            if abs(dx)>max(x2-x1,y2-y1)*2 or abs(dy)>max(x2-x1,y2-y1)*2:
                return None
            return Region(region.kind,(x1+dx,y1+dy,x2+dx,y2+dy))
        except cv2.error:
            return None

    @staticmethod
    def censor(frame, regions):
        output = frame.copy()
        mosaic_frame = None
        height,width = frame.shape[:2]
        for region,predicted in regions:
            x1,y1,x2,y2 = region.box
            p = int(max(x2-x1,y2-y1)*(0.25 if predicted else 0.10))
            x1,y1 = max(0,x1-p),max(0,y1-p)
            x2,y2 = min(width,x2+p),min(height,y2+p)
            if x1>=x2 or y1>=y2:
                continue
            if mosaic_frame is None:
                block = 48
                small = cv2.resize(
                    frame,
                    (max(1, width // block), max(1, height // block)),
                    interpolation=cv2.INTER_AREA
                )
                mosaic_frame = cv2.resize(
                    small, (width, height),
                    interpolation=cv2.INTER_NEAREST
                )

            output[y1:y2,x1:x2] = mosaic_frame[y1:y2,x1:x2]
        return output

    def _release(self,target):
        ts=target["timestamp"]
        while self.history and ts-self.history[0]["timestamp"]>self.lookback:
            self.history.popleft()
        if target["error"]:
            return
        tracks=target["tracks"]
        masks=[(region,False) for region in tracks.values()]
        anchors=missing_anchors(tracks,list(self.history),self.frames,ts,self.lookback)
        for track_id,(before,after) in anchors.items():
            region=None
            if before and after:
                span=after["timestamp"]-before["timestamp"]
                if span>0 and span<=2*self.lookback:
                    region=interpolate(before["tracks"][track_id],
                                       after["tracks"][track_id],
                                       (ts-before["timestamp"])/span)
            if region is None:
                sources=sorted((f for f in (before,after) if f is not None),
                               key=lambda f:abs(f["timestamp"]-ts))
                for source in sources:
                    if target["unsafe"] or abs(source["timestamp"]-ts)<=0.12:
                        region=self.project(source,target,track_id)
                        if region is not None:
                            break
            if region is not None:
                masks.append((region,True))
                self.recovered+=1
        if target["unsafe"] and not any(r.kind!="FACE" for r,_ in masks):
            self.unresolved+=1
        self.last_output=self.censor(target["frame"],masks)
        if tracks:
            self.history.append({"gray":target["gray"],"timestamp":ts,"tracks":tracks})

    def submit_frame(self, frame, timestamp):

        gray = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            (320, 180)
        )

        if len(self.frames) == self.frames.maxlen:
            self.dropped += 1

        self.frames.append({
            "frame": frame.copy(),
            "gray": gray,
            "timestamp": timestamp,
            "unsafe": False,
            "error": False,
            "tracks": {},
            "analyzed": False
        })

    def submit_analysis(self, timestamp, regions, unsafe, error):

        for entry in self.frames:

            if entry["timestamp"] == timestamp:

                entry["unsafe"] = unsafe
                entry["error"] = error
                entry["analyzed"] = True

                if not error:
                    entry["tracks"] = self.matcher.assign(
                        regions, timestamp
                    )

                return True

        return False

    def release_ready(self):

        cutoff = time.monotonic() - self.delay
        released = 0

        while self.frames and self.frames[0]["timestamp"] <= cutoff:

            previous = self.last_output

            self._release(self.frames.popleft())

            if self.last_output is not previous:
                released += 1

        return self.last_output, released

    def push(self,frame,timestamp,unsafe,regions=(),error=False):
        gray=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(320,180))
        if len(self.frames)==self.frames.maxlen:
            self.dropped+=1
        self.frames.append({"frame":frame.copy(),"gray":gray,"timestamp":timestamp,
                            "unsafe":unsafe,"error":error,
                            "tracks":{} if error else self.matcher.assign(regions,timestamp)})
        cutoff=time.monotonic()-self.delay
        while self.frames and self.frames[0]["timestamp"]<=cutoff:
            self._release(self.frames.popleft())
        return self.last_output


