"""Basic self-driving car: a neural network learns to steer from camera images.

    python main.py collect           # autopilot drives and records data
    python main.py collect --manual  # you drive (A/D to steer, Q to stop)
    python main.py train             # train the neural network
    python main.py test              # network drives; saves demo.mp4
    python main.py test --track 2    # track it has never seen
"""
import argparse

from selfdriving.data import collect
from selfdriving.evaluate import evaluate
from selfdriving.model import train


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=["collect", "train", "test"])
    p.add_argument("--manual", action="store_true", help="drive yourself while collecting")
    p.add_argument("--track", type=int, choices=[1, 2], default=1)
    p.add_argument("--show", action="store_true", help="watch the test in a window")
    a = p.parse_args()
    if a.command == "collect":
        collect(a.manual)
    elif a.command == "train":
        train()
    else:
        evaluate(a.track, a.show)


if __name__ == "__main__":
    main()
