import cv2

SIZE = (1200, 470)

def prepare(frame):
    return cv2.resize(frame[1410:2158, 8:1915], SIZE)