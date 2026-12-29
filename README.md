# Self-Driving Car (Behavioral Cloning)

A neural network learns to steer a car in a 2D simulator, using only a camera view of the road.

![demo](docs/demo.gif)

## Quick start
Needs Python 3.10 or newer.

    pip install -r requirements.txt
    python main.py test --show     # drive with the included trained model

## Train your own model
    python main.py collect           # autopilot records training data
    python main.py train             # saves models/model.npz
    python main.py test --track 2    # unseen track, saves demo.mp4

To learn from your own driving, use `python main.py collect --manual`
(click the window; A = left, D = right, Q = stop).

## How it works
1. **Camera:** 32x32 grayscale view of the road ahead.
2. **Data:** a rule-based autopilot drives, with random nudges so recovery is learned.
3. **Model:** fully connected network (1024-64-32-1) in NumPy, trained with Adam.
4. **Test:** the network controls steering; speed is fixed.

## Results
600 steps each, model trained on autopilot data from track 1.

| Track | Times off road | Average distance from centre |
|---|---|---|
| 1 (training) | 0 | 2.2 px |
| 2 (unseen) | 0 | 2.2 px |

Road half-width is 35 px.

## Project structure
    main.py                 command line entry point
    selfdriving/            simulator, data collection, model, evaluation
    models/model.npz        trained model
    tests/                  end-to-end test

## Run tests
    python -m unittest discover -s tests -t . -v

## Limitations and future work
Simple 2D world with no traffic, signs or speed control. Next steps could be a CNN,
obstacle avoidance or a 3D simulator.
