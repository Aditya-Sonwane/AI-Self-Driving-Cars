"""Tracks, car physics, camera and the autopilot teacher."""
import cv2
import numpy as np

SPEED = 6.0       # pixels moved per step
MAX_TURN = 0.09   # radians per step at full steering
ROAD = 70         # road width in pixels
SIZE = 1000       # size of the square world


def make_track(number):
    """Return the centre line (N x 2) and a picture of the world."""
    t = np.linspace(0, 2 * np.pi, 800, endpoint=False)
    if number == 1:
        r = 320 + 60 * np.sin(3 * t) + 25 * np.cos(5 * t)
    else:  # unseen test track
        r = 320 + 45 * np.cos(2 * t) + 40 * np.sin(4 * t)
    line = np.stack([SIZE / 2 + r * np.cos(t), SIZE / 2 + r * np.sin(t)], axis=1)
    world = np.full((SIZE, SIZE), 90, np.uint8)  # grass
    pts = line.astype(np.int32)
    cv2.polylines(world, [pts], True, 255, ROAD + 8)  # white edges
    cv2.polylines(world, [pts], True, 40, ROAD)       # dark road
    return line, world


class Car:
    def __init__(self, line):
        self.pos = line[0].copy()
        d = line[5] - line[0]
        self.angle = np.arctan2(d[1], d[0])

    def step(self, steer):
        self.angle += float(np.clip(steer, -1, 1)) * MAX_TURN
        self.pos += SPEED * np.array([np.cos(self.angle), np.sin(self.angle)])


def camera(world, car):
    """32 x 32 view of the ground just ahead of the car."""
    f = np.array([np.cos(car.angle), np.sin(car.angle)])  # forward
    r = np.array([-f[1], f[0]])                           # right
    far, near, half = 130, 5, 80
    src = np.float32([car.pos + f * far - r * half,    # top left
                      car.pos + f * far + r * half,    # top right
                      car.pos + f * near - r * half])  # bottom left
    dst = np.float32([[0, 0], [63, 0], [0, 63]])
    view = cv2.warpAffine(world, cv2.getAffineTransform(src, dst), (64, 64), borderValue=90)
    return cv2.resize(view, (32, 32), interpolation=cv2.INTER_AREA)


def off_centre(line, car):
    return np.min(np.linalg.norm(line - car.pos, axis=1))


def autopilot(line, car):
    """Teacher: aim at a point on the centre line a little way ahead."""
    i = np.argmin(np.linalg.norm(line - car.pos, axis=1))
    target = line[(i + 18) % len(line)] - car.pos
    error = np.arctan2(target[1], target[0]) - car.angle
    error = np.arctan2(np.sin(error), np.cos(error))  # wrap to -pi..pi
    return float(np.clip(error * 2 / MAX_TURN * SPEED / 45, -1, 1))


def show(world, car, view, text):
    frame = cv2.cvtColor(world, cv2.COLOR_GRAY2BGR)
    f = np.array([np.cos(car.angle), np.sin(car.angle)])
    r = np.array([-f[1], f[0]])
    tri = np.int32([car.pos + f * 18, car.pos - f * 10 + r * 10, car.pos - f * 10 - r * 10])
    cv2.fillPoly(frame, [tri], (0, 0, 255))
    inset = cv2.resize(view, (200, 200), interpolation=cv2.INTER_NEAREST)
    frame[10:210, 10:210] = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)
    cv2.putText(frame, text, (230, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return cv2.resize(frame, (600, 600))
