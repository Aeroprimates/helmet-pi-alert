from contextlib import redirect_stderr
import io
import os
from queue import Full
import unittest
from unittest.mock import Mock, patch

import preview


class PreviewTests(unittest.TestCase):
    def test_headless_skips_gui(self):
        with (patch.dict(os.environ, {"DISPLAY": "", "WAYLAND_DISPLAY": ""}),
              redirect_stderr(io.StringIO()), patch("multiprocessing.get_context") as spawn,
              preview.open_window() as submit):
            self.assertIsNone(submit)
            spawn.assert_not_called()

    @patch.dict(os.environ, {"DISPLAY": ":0"})
    def test_slow_or_closed_window_never_waits_for_a_frame(self):
        with patch("multiprocessing.get_context") as spawn:
            ctx = spawn.return_value
            process = ctx.Process.return_value
            frames = ctx.Queue.return_value
            frames.put_nowait.side_effect = [None, Full()]
            with preview.open_window() as submit:
                ctx.Queue.assert_called_once_with(maxsize=1)
                process.start.assert_called_once()
                submit(1, "frame", "boxes")
                frames.put_nowait.assert_called_once_with((1, "frame", "boxes"))
                submit(2, "busy", "boxes")
                process.is_alive.return_value = False
                submit(3, "closed", "boxes")
            self.assertEqual(frames.put_nowait.call_count, 2)
            ctx.Event.return_value.set.assert_called_once()
            process.join.assert_called_once()
            frames.close.assert_called_once()

    @patch.dict(os.environ, {"DISPLAY": ":0"})
    def test_failed_start_falls_back_to_detection(self):
        with (patch("multiprocessing.get_context", side_effect=OSError("unavailable")),
              redirect_stderr(io.StringIO()), preview.open_window() as submit):
            self.assertIsNone(submit)

    @patch.dict(os.environ, {"DISPLAY": ":0"})
    def test_queue_failure_disables_only_the_viewer(self):
        with patch("multiprocessing.get_context") as spawn, redirect_stderr(io.StringIO()):
            ctx = spawn.return_value
            ctx.Queue.return_value.put_nowait.side_effect = OSError("closed")
            with preview.open_window() as submit:
                submit(1, "first", "boxes")
                submit(2, "second", "boxes")
                ctx.Queue.return_value.put_nowait.assert_called_once()
                ctx.Event.return_value.set.assert_called_once()

    def test_draw_scales_boxes_and_clears_stale_labels(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("Preview rendering requires OpenCV and NumPy")
        view, tk = Mock(), Mock()
        view.winfo_width.return_value = 640
        view.winfo_height.return_value = 480
        view.bbox.return_value = (10, 20, 80, 40)
        image = np.zeros((120, 320, 3), np.uint8)
        boxes = [[0, 0, 50, 40, .91, 0], [55, 5, 120, 55, .86, 1]]
        preview._draw(view, tk, cv2, image, boxes)
        self.assertEqual(view.create_rectangle.call_args_list[0].args, (0, 120, 100, 200))
        labels = [call.kwargs["text"] for call in view.create_text.call_args_list]
        self.assertEqual(labels, ["Helmet  91%", "No helmet  86%"])
        preview._draw(view, tk, cv2, image, [])
        self.assertEqual(view.delete.call_count, 2)
        self.assertEqual(view.create_text.call_count, 2)
        self.assertEqual(view.create_image.call_count, 2)
