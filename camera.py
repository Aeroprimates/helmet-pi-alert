"""V4L2 producer for the 640 px, two-class EAI helmet model."""

from datetime import datetime, timedelta, timezone
from queue import Empty, Queue
import sys
import threading


TAIPEI = timezone(timedelta(hours=8))


def preprocess(frame):
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    scale = 640 / max(width, height)
    w, h = round(width * scale), round(height * scale)
    x, y = (640 - w) // 2, (640 - h) // 2
    padded = np.full((640, 640, 3), 114, dtype=np.uint8)
    padded[y:y + h, x:x + w] = cv2.resize(frame, (w, h))
    rgb = padded[..., ::-1].transpose(2, 0, 1)
    batch = np.ascontiguousarray(rgb[None], dtype=np.float32)
    batch /= 255.0
    return batch, (scale, x, y)


def postprocess(prediction, transform, shape):
    """Undo letterboxing, then suppress overlaps across both classes as in v7."""
    import numpy as np

    scale, left, top = transform
    height, width = shape[:2]
    rows = prediction[0]
    boxes = rows[rows[:, 4] >= 0.25]
    boxes[:, :4:2] = np.clip((boxes[:, :4:2] - left) / scale, 0, width - 1)
    boxes[:, 1:4:2] = np.clip((boxes[:, 1:4:2] - top) / scale, 0, height - 1)

    areas = np.maximum(0, boxes[:, 2:4] - boxes[:, :2]).prod(axis=1)
    remaining = np.argsort(-boxes[:, 4])
    kept = []
    while remaining.size:
        best, rest = remaining[0], remaining[1:]
        kept.append(best)
        start = np.maximum(boxes[best, :2], boxes[rest, :2])
        end = np.minimum(boxes[best, 2:4], boxes[rest, 2:4])
        overlap = np.maximum(0, end - start).prod(axis=1)
        union = areas[best] + areas[rest] - overlap
        remaining = rest[overlap / np.maximum(union, 1e-9) <= 0.5]
    return boxes[kept]


class Detector:
    def __init__(self, model):
        import cv2
        import onnxruntime as ort

        cv2.setNumThreads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inp, = self.session.get_inputs()
        out, = self.session.get_outputs()
        if (inp.shape != [1, 3, 640, 640] or out.shape != [1, 300, 6]
                or inp.type != "tensor(float)" or out.type != "tensor(float)"):
            raise ValueError("ONNX 模型須為 FP32 輸入 [1,3,640,640]、輸出 [1,300,6]")
        self.name = inp.name

    def detect(self, frame):
        tensor, transform = preprocess(frame)
        prediction, = self.session.run(None, {self.name: tensor})
        return postprocess(prediction, transform, frame.shape)


def _capture(device, frames, done):
    """Only this thread owns the capture handle, including reconnect and release."""
    import cv2

    device = int(device) if str(device).isdecimal() else device
    while not done.is_set():
        cap = None
        try:
            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise OSError("無法開啟裝置，請檢查連線與 video 群組權限")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            warmup = 10
            while not done.is_set():
                ok, image = cap.read()
                captured = datetime.now(TAIPEI)
                if not ok or image is None or not image.size:
                    raise OSError("相機停止輸出影像")
                if warmup:
                    warmup -= 1
                    if not warmup:
                        print(f"相機 {device} 已連線，影像 {image.shape[1]}×{image.shape[0]}",
                              file=sys.stderr, flush=True)
                    continue
                # One producer, one consumer. Discard any frame still awaiting inference.
                try:
                    frames.get_nowait()
                except Empty:
                    pass
                frames.put_nowait((captured, image))
        except (cv2.error, OSError) as exc:
            print(f"相機 {device}：{exc}，3 秒後重連", file=sys.stderr, flush=True)
        finally:
            if cap is not None:
                cap.release()
        done.wait(3)


def run(config, emit, stop):
    """Emit one anonymous zone observation for each frame with any bare head."""
    detector = Detector(config["model"])
    preview = config.get("preview")
    frames = Queue(maxsize=1)
    done = threading.Event()
    reader = threading.Thread(target=_capture, args=(config["device"], frames, done),
                              name="v4l2", daemon=True)
    reader.start()
    try:
        while not stop.is_set():
            try:
                captured, image = frames.get(timeout=0.25)
            except Empty:
                if not reader.is_alive():
                    raise RuntimeError("相機擷取執行緒意外停止")
                continue
            boxes = detector.detect(image)
            if not stop.is_set() and (boxes[:, 5] == 1).any():
                emit({"worker_id": None, "observed_at": captured.isoformat(timespec="milliseconds"),
                      "zone_id": config["zone_id"], "source": "camera", "helmet_state": "not_worn"})
            if preview and not stop.is_set():
                preview(captured, image, boxes)
    finally:
        done.set()
        reader.join(timeout=2)
