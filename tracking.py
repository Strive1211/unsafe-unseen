"""Class-aware geometry and short-lived track IDs (no model dependencies)."""
from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True)
class Region:
    kind: str
    box: tuple[int, int, int, int]


def padded_box(box, width, height, padding=0.15):
    x, y, w, h = map(int, box)
    if w <= 0 or h <= 0:
        return None
    p = int(max(w, h) * padding)
    result = (max(0, x-p), max(0, y-p),
              min(width, x+w+p), min(height, y+h+p))
    return result if result[2] > result[0] and result[3] > result[1] else None


def association_cost(a, b):
    """Reject incompatible classes, sizes and implausibly distant regions."""
    if a.kind != b.kind:
        return None
    ax1, ay1, ax2, ay2 = a.box
    bx1, by1, bx2, by2 = b.box
    aw, ah = ax2-ax1, ay2-ay1
    bw, bh = bx2-bx1, by2-by1
    if min(aw, ah, bw, bh) <= 0:
        return None
    if not (0.4 <= bw/aw <= 2.5 and 0.4 <= bh/ah <= 2.5):
        return None
    dist = hypot((ax1+ax2-bx1-bx2)/2, (ay1+ay2-by1-by2)/2)
    normalized = dist / max(aw, ah, bw, bh)
    if normalized > 1.7:
        return None
    return normalized + 0.15 * (abs(1-bw/aw) + abs(1-bh/ah))


class TrackMatcher:
    def __init__(self, ttl=0.6):
        self.ttl = ttl
        self.active = {}
        self.next_id = 0

    def clear(self):
        self.active.clear()

    def assign(self, regions, timestamp):
        self.active = {i: (t, r) for i, (t, r) in self.active.items()
                       if timestamp-t <= self.ttl}
        candidates = []
        for track_id, (seen, old) in self.active.items():
            for index, region in enumerate(regions):
                cost = association_cost(old, region)
                if cost is not None:
                    candidates.append((cost + 0.2*(timestamp-seen),
                                       track_id, index))
        assigned = {}
        used = set()
        for _, track_id, index in sorted(candidates):
            if index not in used and track_id not in assigned:
                assigned[track_id] = regions[index]
                used.add(index)
        for index, region in enumerate(regions):
            if index not in used:
                assigned[self.next_id] = region
                self.next_id += 1
        for track_id, region in assigned.items():
            self.active[track_id] = (timestamp, region)
        return assigned


def missing_anchors(current, past, future, timestamp, lookback):
    """Find per-track anchors; another visible object cannot hide a track gap."""
    before, after = {}, {}
    for entry in reversed(past):
        if not 0 <= timestamp-entry["timestamp"] <= lookback:
            continue
        for track_id in entry["tracks"]:
            if track_id not in current:
                before.setdefault(track_id, entry)
    for entry in future:
        if entry["timestamp"]-timestamp > lookback:
            break
        if entry.get("error"):
            continue
        for track_id in entry["tracks"]:
            if track_id not in current:
                after.setdefault(track_id, entry)
    return {i: (before.get(i), after.get(i)) for i in before.keys() | after.keys()}


def interpolate(a, b, ratio):
    if a.kind != b.kind:
        return None
    return Region(a.kind, tuple(round(x+(y-x)*ratio) for x,y in zip(a.box,b.box)))
