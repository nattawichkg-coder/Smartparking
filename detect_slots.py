import cv2
import numpy as np
from collections import deque, Counter
from crop_video import prepare, SIZE

THRESHOLD = 0.12

def detect_row(vertical, x1, x2, y1, y2):
    scores = np.count_nonzero(vertical[y1:y2, x1:x2], axis=0)
    best_score, best = -1, []
    for spacing in np.arange(34, 40, 0.5):
        for offset in range(int(spacing)):
            pos = np.arange(offset, len(scores), spacing).astype(int)
            score = np.mean([max(scores[max(0, p-2):p+3]) for p in pos])
            if score > best_score:
                best_score, best = score, pos
    positions = []
    for p in best:
        start = max(0, p-12)
        area = scores[start:p+13]
        peak = np.argmax(area)
        positions.append(x1 + (start + peak if area[peak] >= 12 else p))
    positions = sorted(set(positions))
    return [(a+4, y1+4, b-4, y2-4) for a, b in zip(positions, positions[1:])
            if 23 <= b-a <= 49]

def detect_slots(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 175), (180, 65, 255))
    vertical = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))
    horizontal = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((1, 40), np.uint8))

    def middle(center, left):
        scores = np.count_nonzero(horizontal[center-15:center+15, left:1140], axis=1)
        return center-15+int(np.argmax(scores)) if max(scores) > 30 else center

    m1, m2 = middle(110, 85), middle(350, 150)

    row_a = detect_row(vertical, 75, 1160, m1-76, m1)
    row_b = detect_row(vertical, 110, 1160, m1, m1+76)
    row_c = detect_row(vertical, 145, 1160, m2-76, m2)
    row_d = detect_row(vertical, 180, 1160, m2, m2+76)

    slots = row_a + row_b + row_c + row_d

    names = []
    for zone, row in zip("ABCD", [row_a, row_b, row_c, row_d]):
        for i in range(len(row)):
            names.append(f"{zone}{i+1:02d}")

    return slots, names

class Parking:
    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        self.samples = []
        try:
            for i in range(15):
                ok, frame = self.cap.read()
                if not ok:
                    break
                if i % 3 == 0:
                    frame = prepare(frame)
                    slots, names = detect_slots(frame)
                    if slots:
                        self.samples.append((frame, slots, names))
            if not self.samples:
                raise ValueError('Cannot open video or detect parking slots')

            count = Counter(len(s) for _, s, _ in self.samples).most_common(1)[0][0]

            ref, self.slots, self.names = next(
                (f, s, n) for f, s, n in self.samples if len(s) == count
            )

            self.reference = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
            self.window = cv2.createHanningWindow(SIZE, cv2.CV_32F)
            self.reset()
        except Exception:
            self.cap.release()
            raise

    def reset(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.dx = self.dy = 0.0
        self.history = [deque(maxlen=7) for _ in self.slots]

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            self.reset()
            ok, frame = self.cap.read()
        if not ok:
            return None
        frame = prepare(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        shift, response = cv2.phaseCorrelate(self.reference.copy(), gray.astype(np.float32), self.window)
        if response > 0.20 and max(map(abs, shift)) < 60:
            self.dx = self.dx * 0.65 + shift[0] * 0.35
            self.dy = self.dy * 0.65 + shift[1] * 0.35

        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
        free = occupied = 0
        for i, (x1, y1, x2, y2) in enumerate(self.slots):
            x1, x2 = x1+round(self.dx), x2+round(self.dx)
            y1, y2 = y1+round(self.dy), y2+round(self.dy)
            if x1 < 0 or y1 < 0 or x2 > SIZE[0] or y2 > SIZE[1]:
                self.history[i].clear()
                continue
            crop = edges[y1:y2, x1:x2]
            if not crop.size:
                continue

            self.history[i].append(cv2.countNonZero(crop) / crop.size)
            available = np.mean(self.history[i]) < THRESHOLD
            free += int(available)
            occupied += int(not available)
            color = (0, 255, 0) if available else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                frame, self.names[i],
                (x1 + 2, y1 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35, color, 1
            )
        return frame, free, occupied