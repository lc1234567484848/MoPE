# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from ultralytics.engine.model import Model
from ultralytics.models.yolo import detect
from ultralytics.nn.tasks import DetectionModel


class YOLO(Model):
    """PyTorch detection interface for MoPE-L."""

    @property
    def task_map(self):
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": detect.PreferenceDetectionTrainer,
                "validator": detect.DetectionValidator,
                "predictor": detect.DetectionPredictor,
            }
        }
