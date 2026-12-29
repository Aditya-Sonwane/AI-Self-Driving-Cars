"""Record training data by autopilot or by hand."""
import cv2
import numpy as np

from .simulator import ROAD, Car, autopilot, camera, make_track, off_centre, show


def collect(manual=False, steps=6000, path="data.npz"):
    rng = np.random.default_rng(0)
    line, world = make_track(1)
    car = Car(line)
    images, labels = [], []
    steer, noise = 0.0, 0.0
    for i in range(steps):
        view = camera(world, car)
        if manual:
            cv2.imshow("drive (A/D, Q to stop)", show(world, car, view, f"frames {i}"))
            key = cv2.waitKey(50) & 0xFF
            if key == ord("q"):
                break
            steer = -0.6 if key == ord("a") else 0.6 if key == ord("d") else steer * 0.5
            label = drive = steer
        else:
            # Random nudges push the car off centre, so it also learns to recover.
            if i % 25 == 0:
                noise = rng.uniform(-0.6, 0.6)
            label = autopilot(line, car)
            drive = label + noise
        images.append(view)
        labels.append(label)
        car.step(drive)
        if off_centre(line, car) > ROAD / 2:
            car = Car(line)
    if manual:
        cv2.destroyAllWindows()
    if len(images) < 100:
        raise SystemExit(f"Only {len(images)} frames recorded; drive longer (at least 100).")
    np.savez_compressed(path, images=np.array(images), labels=np.float32(labels))
    print(f"Saved {len(images)} frames to {path}")
