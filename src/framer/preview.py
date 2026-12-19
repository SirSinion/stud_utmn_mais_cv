import tkinter as tk
from collections.abc import Callable

import cv2
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import NormalizedLandmark
from PIL import Image, ImageTk

from detector.hand_observation import LandmarkID
from features.hand_features import FINGER_PAIRS, HandFeatures
from fomt.runtime.gesture_matcher import (
    RecognitionProfile,
    finger_mask,
    is_touching,
    motion_labels,
    orientation_labels,
)
from tracking.tracked_hand import TrackedHand
from .gesture_duration import GestureDurations


class Preview:
    def __init__(
        self,
        stop: Callable[[], None],
        *,
        profile: RecognitionProfile = RecognitionProfile(),
    ):
        self._profile = profile
        try:
            self.window = tk.Tk()
        except tk.TclError as error:
            raise OSError(f"Не удалось открыть окно: {error}") from error

        self._durations = GestureDurations(profile=profile)
        self.window.title("Камера · Esc / Q — выход")
        self.window.protocol("WM_DELETE_WINDOW", stop)
        for key in ("<Escape>", "<q>", "<Q>"):
            self.window.bind(key, lambda event: stop())

        self.label = tk.Label(self.window)
        self.label.pack()
        self.landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
        self.connection_style = (
            vision.drawing_styles.get_default_hand_connections_style()
        )

    def show(
        self,
        frame: cv2.typing.MatLike,
        hands: list[TrackedHand],
        features: list[HandFeatures],
        timestamp_ms: int,
        status: tuple[str, str] | None = None,
    ) -> None:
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
            cv2.putText(
                mirrored, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
            )

        durations = self._durations.update(timestamp_ms, features)
        for row, values in enumerate(features):
            scores = "  ".join(
                f"{name} {value:.2f}" if value is not None else f"{name} --"
                for name, value in zip("TIMRP", values.fingers)
            )
            palm, direction = orientation_labels(values.orientation)
            movement = " ".join(motion_labels(values.motion, self._profile)) or "?"
            elapsed = durations.get(values.track_id)
            duration = f"{elapsed}ms" if elapsed is not None else "?"
            line = (
                f"#{values.track_id}  F [{finger_mask(values)}]  "
                f"O [{palm or '?'}:{direction or '?'}]  M [{movement}]  T [{duration}]"
            )
            font = cv2.FONT_HERSHEY_SIMPLEX
            for i, text in enumerate((line, scores)):
                text_width = cv2.getTextSize(text, font, 1, 1)[0][0]
                scale = min(0.65, (width - 16) / text_width)
                origin = (6, 22 + row * 53 + i * 23)
                cv2.putText(
                    mirrored, text, origin, font, scale, (0, 0, 0), 3, cv2.LINE_AA
                )
                cv2.putText(
                    mirrored, text, origin, font, scale, (255, 255, 255), 1, cv2.LINE_AA
                )

        display = _with_distances(mirrored, features)
        if status:
            top = display.shape[0]
            display = cv2.copyMakeBorder(
                display, 0, 56, 0, 0, cv2.BORDER_CONSTANT, value=(32, 29, 27)
            )
            for row, text in enumerate(status):
                if text:
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scale = min(
                        0.55, (width - 16) / cv2.getTextSize(text, font, 1, 1)[0][0]
                    )
                    cv2.putText(
                        display,
                        text,
                        (6, top + 20 + row * 24),
                        font,
                        scale,
                        (160, 235, 255),
                        1,
                        cv2.LINE_AA,
                    )
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        self.image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.label.configure(image=self.image)
        self.window.update()

    def close(self) -> None:
        self.window.destroy()


def _with_distances(
    frame: cv2.typing.MatLike, features: list[HandFeatures]
) -> cv2.typing.MatLike:
    """Два постоянных места под кадром, чтобы окно не меняло размер при потере руки."""
    height, width = frame.shape[:2]
    panel = cv2.copyMakeBorder(
        frame, 0, 112, 0, 0, cv2.BORDER_CONSTANT, value=(32, 29, 27)
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(0.55, width / 1160)
    column = width / 5.6
    for row, hand in enumerate(features):
        y = height + 21 + row * 56
        cv2.putText(
            panel,
            f"#{hand.track_id}",
            (5, y),
            font,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        for i, pair in enumerate(FINGER_PAIRS):
            value = hand.distances.get(pair)
            contact = is_touching(hand, pair)
            label = "+".join(pair) if contact else pair
            score = "--" if value is None else f"{value:.2f}"
            color = (100, 245, 120) if contact else (205, 205, 205)
            origin = (int(column * (0.6 + i % 5)), y + 23 * (i // 5))
            cv2.putText(
                panel, f"{label} {score}", origin, font, scale, color, 1, cv2.LINE_AA
            )
    return panel
