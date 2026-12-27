from datetime import datetime
from queue import Queue
import threading
import unittest
from unittest.mock import Mock, patch

import camera

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "Camera tests require OpenCV and NumPy")
class CameraTests(unittest.TestCase):
    def test_rgb_padding_and_scaling(self):
        image = np.full((100, 200, 3), (15, 25, 35), dtype=np.uint8)
        tensor, transform = camera.preprocess(image)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertTrue(tensor.flags.c_contiguous)
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(transform, (3.2, 0, 160))
        np.testing.assert_allclose(tensor[0, :, 159, 0], [114 / 255] * 3)
        np.testing.assert_allclose(tensor[0, :, 160, 0], np.array([35, 25, 15]) / 255)

    def test_clipping_confidence_and_cross_class_suppression(self):
        output = np.zeros((1, 300, 6), dtype=np.float32)
        self.assertEqual(camera.postprocess(output, (2, 0, 80), (240, 320, 3)).shape, (0, 6))
        output[0, :4] = [
            [0, 80, 80, 160, .7, 1],
            [-2, 79, 80, 160, .8, 0],
            [100, 100, 660, 600, .25, 1],
            [300, 100, 303, 110, .24, 1],
        ]
        boxes = camera.postprocess(output, (2, 0, 80), (240, 320, 3))
        np.testing.assert_allclose(boxes, [
            [0, 0, 40, 40, .8, 0],
            [50, 10, 319, 239, .25, 1],
        ])

    def test_disconnect_releases_before_retry_and_keeps_latest_frame(self):
        first = Mock()
        first.read.return_value = False, None
        second = Mock()
        done = threading.Event()
        frames = Queue(maxsize=1)
        pixels = iter(range(12))

        def next_image():
            pixel = next(pixels)
            if pixel == 11:
                done.set()
            return True, np.full((2, 2, 3), pixel, dtype=np.uint8)

        second.read.side_effect = next_image

        def reconnect(delay):
            first.release.assert_called_once()
            self.assertEqual(delay, 3)

        with patch.object(done, "wait", side_effect=reconnect), \
                patch.object(cv2, "VideoCapture", side_effect=[first, second]) as open_camera:
            camera._capture("/dev/video0", frames, done)
        self.assertEqual(open_camera.call_count, 2)
        open_camera.assert_called_with("/dev/video0", cv2.CAP_V4L2)
        second.release.assert_called_once()
        stamp, image = frames.get_nowait()
        self.assertEqual(stamp.tzinfo, camera.TAIPEI)
        self.assertTrue((image == 11).all())

    def test_multiple_bare_heads_emit_one_anonymous_event(self):
        stop = threading.Event()
        events = []

        def emit(event):
            events.append(event)
            stop.set()

        def capture(device, frames, done):
            frames.put((datetime.now(camera.TAIPEI), "helmet"))
            frames.put((datetime.fromisoformat("2026-01-02T03:04:05.123456+08:00"), "two"))
            done.wait(1)

        with patch.object(camera, "_capture", capture), patch.object(camera, "Detector") as model:
            model.return_value.detect.side_effect = [
                np.zeros((1, 6)), np.ones((2, 6))
            ]
            camera.run({"model": "mock", "device": "0", "zone_id": "A"}, emit, stop)
        self.assertEqual(events, [{
            "worker_id": None,
            "observed_at": "2026-01-02T03:04:05.123+08:00",
            "zone_id": "A",
            "source": "camera",
            "helmet_state": "not_worn",
        }])

    def test_preview_gets_all_inferred_frames_without_extra_observations(self):
        stop = threading.Event()
        events, shown = [], []
        detections = [np.empty((0, 6)), np.zeros((1, 6)), np.ones((2, 6))]

        def capture(device, frames, done):
            for image in ("empty", "helmet", "bare"):
                frames.put((datetime.now(camera.TAIPEI), image))
            done.wait(1)

        def show(captured, image, boxes):
            shown.append((image, len(boxes)))
            if image == "bare":
                stop.set()

        with patch.object(camera, "_capture", capture), patch.object(camera, "Detector") as model:
            model.return_value.detect.side_effect = detections
            camera.run({"model": "mock", "device": "0", "zone_id": "A", "preview": show},
                       events.append, stop)
        self.assertEqual(shown, [("empty", 0), ("helmet", 1), ("bare", 2)])
        self.assertEqual([row["helmet_state"] for row in events], ["not_worn"])
        self.assertEqual(model.return_value.detect.call_count, 3)
