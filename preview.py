"""Optional desktop viewer. The station never waits for the GUI to render a frame."""
from contextlib import contextmanager
import os
from queue import Empty, Full
import sys
import time


@contextmanager
def open_window():
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("未偵測到桌面，將繼續執行無視窗偵測。", file=sys.stderr)
        yield None
        return

    # Keep Tk on its own main thread. Losing the display must not stop alerts.
    try:
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        frames = ctx.Queue(maxsize=1)
        frames.cancel_join_thread()  # A closed window may leave a frame in the pipe.
        done = ctx.Event()
        process = ctx.Process(target=_viewer, args=(frames, done), name="preview", daemon=True)
        process.start()
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"無法啟動預覽，將繼續偵測：{exc}", file=sys.stderr)
        yield None
        return

    active = True

    def submit(captured, image, boxes):
        nonlocal active
        if not active:
            return
        try:
            active = process.is_alive()
            if active:
                frames.put_nowait((captured, image, boxes))
        except Full:
            pass  # Drop a preview frame instead of delaying the next inference.
        except (OSError, RuntimeError, ValueError) as exc:
            active = False
            done.set()
            print(f"預覽傳輸中斷，將繼續偵測：{exc}", file=sys.stderr)

    try:
        yield submit
    finally:
        done.set()
        process.join(timeout=1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        frames.close()


def _viewer(frames, done):
    from multiprocessing import parent_process
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # The parent handles Ctrl+C.
    try:
        import tkinter as tk
    except ImportError:
        print("預覽需要 Tk，請執行 sudo apt install python3-tk。偵測仍在運作。", file=sys.stderr)
        return
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"無法開啟相機視窗，將繼續偵測：{exc}", file=sys.stderr)
        return

    import cv2
    cv2.setNumThreads(1)
    root.title("Helmet Pi  |  Camera")
    root.bind("<Escape>", lambda event: root.destroy())
    width = min(640, root.winfo_screenwidth() - 32)
    height = min(480, root.winfo_screenheight() - 112)
    view = tk.Canvas(root, width=width, height=height, bg="#101820", highlightthickness=0)
    status = tk.Label(root, bg="#182531", fg="white", anchor="w", padx=12, pady=6)
    status.pack(side="bottom", fill="x")
    view.pack(fill="both", expand=True)
    parent = parent_process()
    last_frame = None

    def close_on_error(error_type, error, traceback):
        print(f"預覽顯示失敗，將繼續偵測：{error}", file=sys.stderr)
        root.destroy()

    root.report_callback_exception = close_on_error

    def refresh():
        nonlocal last_frame
        if done.is_set() or (parent and not parent.is_alive()):
            root.destroy()
            return
        try:
            captured, image, boxes = frames.get_nowait()
        except Empty:
            if last_frame is not None and time.monotonic() - last_frame > 3:
                last_frame = None
                view.delete("all")
                view.photo = None
                status.configure(text="Waiting for camera...", fg="#ffd081")
        else:
            last_frame = time.monotonic()
            _draw(view, tk, cv2, image, boxes)
            bare = int((boxes[:, 5] == 1).sum())
            status.configure(text=f"LIVE    {captured:%H:%M:%S}      Helmet  {len(boxes) - bare}"
                                  f"      No helmet  {bare}", fg="#ff907e" if bare else "#83e5bd")
        root.after(40, refresh)

    status.configure(text="Waiting for camera...", fg="#ffd081")
    root.after(40, refresh)
    root.mainloop()


def _draw(view, tk, cv2, image, boxes):
    """Fit the entire frame and its model coordinates into the resizable window."""
    width, height = view.winfo_width(), view.winfo_height()
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    left, top = (width - size[0]) // 2, (height - size[1]) // 2
    if size != (w, h):
        image = cv2.resize(image, size)
    _, data = cv2.imencode(".ppm", image)
    view.photo = tk.PhotoImage(master=view, data=data.tobytes(), format="PPM")
    view.delete("all")
    view.create_image(left, top, image=view.photo, anchor="nw")
    for x1, y1, x2, y2, score, cls in boxes:
        label, color = ("No helmet", "#ff6959") if cls == 1 else ("Helmet", "#49e3a6")
        x, y = left + x1 * scale, top + y1 * scale
        view.create_rectangle(x, y, left + x2 * scale, top + y2 * scale, outline=color, width=2)
        tag = view.create_text(x + 4, max(12, y - 11), anchor="w", fill="#101820",
                               font=("sans-serif", 10, "bold"), text=f"{label}  {score:.0%}")
        a, b, c, d = view.bbox(tag)
        if c > width - 3:
            view.move(tag, width - 3 - c, 0)
            a, b, c, d = view.bbox(tag)
        bg = view.create_rectangle(a - 3, b - 1, c + 3, d + 1, fill=color, outline="")
        view.tag_lower(bg, tag)
