import tkinter as tk
from collections.abc import Callable

import cv2
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import NormalizedLandmark
from PIL import Image, ImageTk

from detector.hand_observation import LandmarkID
from tracking.tracked_hand import TrackedHand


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

    def show(self, frame: cv2.typing.MatLike, hands: list[TrackedHand]) -> None:
        annotated = frame.copy()
        for hand in hands:
            points = hand.observation.image_landmarks
            vision.drawing_utils.draw_landmarks(
                annotated,
                [NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in points],
                vision.HandLandmarksConnections.HAND_CONNECTIONS,
                self.landmark_style,
                self.connection_style,
            )

        mirrored = cv2.flip(annotated, 1)
        height, width = mirrored.shape[:2]
        for hand in hands:
            wrist = hand.observation.image_landmarks[LandmarkID.WRIST]
            text = f"#{hand.track_id} {hand.tracking_status.value}"
            x = max(0, min(int((1 - wrist.x) * width), width - 160))
            y = max(18, min(int(wrist.y * height) + 22, height - 5))
            cv2.putText(mirrored, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
        self.image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.label.configure(image=self.image)
        self.window.update()

    def close(self) -> None:
        self.window.destroy()
