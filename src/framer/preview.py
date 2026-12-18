import tkinter as tk
from collections.abc import Callable

import cv2
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import NormalizedLandmark
from PIL import Image, ImageTk

from detector.hand_observation import HandObservation


class Preview:
    def __init__(self, stop: Callable[[], None]):
        try:
            self.window = tk.Tk()
        except tk.TclError as error:
            raise OSError(f"Не удалось открыть окно: {error}") from error

        self.window.title("Камера · Esc / Q — выход")
        self.window.protocol("WM_DELETE_WINDOW", stop)
        for key in ("<Escape>", "<q>", "<Q>"):
            self.window.bind(key, lambda event: stop())

        self.label = tk.Label(self.window)
        self.label.pack()
        self.landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
        self.connection_style = vision.drawing_styles.get_default_hand_connections_style()

    def show(self, frame: cv2.typing.MatLike, observations: list[HandObservation]) -> None:
        annotated = frame.copy()
        for hand in observations:
            vision.drawing_utils.draw_landmarks(
                annotated,
                [NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in hand.image_landmarks],
                vision.HandLandmarksConnections.HAND_CONNECTIONS,
                self.landmark_style,
                self.connection_style,
            )

        rgb = cv2.cvtColor(cv2.flip(annotated, 1), cv2.COLOR_BGR2RGB)
        self.image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.label.configure(image=self.image)
        self.window.update()

    def close(self) -> None:
        self.window.destroy()
