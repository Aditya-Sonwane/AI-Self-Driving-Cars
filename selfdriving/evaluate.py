"""Let the trained network drive."""
import cv2
import numpy as np

from .model import load, predict, prepare
from .simulator import ROAD, Car, camera, make_track, off_centre, show


def evaluate(track=1, display=False, steps=600, model_path="models/model.npz", video_path="demo.mp4"):
    model = load(model_path)
    line, world = make_track(track)
    car = Car(line)
    video = None
    if video_path:
        video = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (600, 600))
    crashes, errors = 0, []
    for i in range(steps):
        view = camera(world, car)
        steer = float(predict(model, prepare(view[None]))[0][0, 0])
        car.step(steer)
        errors.append(off_centre(line, car))
        if errors[-1] > ROAD / 2:
            crashes += 1
            car = Car(line)
        frame = show(world, car, view, f"steer {steer:+.2f}  crashes {crashes}")
        if video:
            video.write(frame)
        if display:
            cv2.imshow("self-driving test", frame)
            if cv2.waitKey(20) & 0xFF == ord("q"):
                break
    if video:
        video.release()
    if display:
        cv2.destroyAllWindows()
    print(f"Track {track}: {len(errors)} steps, {crashes} times off road, "
          f"average distance from centre {np.mean(errors):.1f} px (road half-width {ROAD // 2})")
    return crashes, float(np.mean(errors))
