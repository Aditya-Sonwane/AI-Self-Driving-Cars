import os
import tempfile
import unittest

from selfdriving.data import collect
from selfdriving.evaluate import evaluate
from selfdriving.model import train


class PipelineTest(unittest.TestCase):
    def test_collect_train_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data.npz")
            model = os.path.join(tmp, "model.npz")
            collect(path=data)
            train(data_path=data, model_path=model)
            for track in (1, 2):
                crashes, _ = evaluate(track, model_path=model, video_path=None)
                self.assertEqual(crashes, 0)


if __name__ == "__main__":
    unittest.main()
