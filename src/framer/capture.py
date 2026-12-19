import os
import signal
import subprocess

from detector.hand_detector import HandDetector
from features.extractor import FeatureExtractor
from tracking.hand_tracker import HandTracker

from .camera import Camera
from .runtime_session import RuntimeSession


def capture(index: int, debug: bool, *, execute: bool = False) -> None:
    running = True

    def stop(*_) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    try:
        session = RuntimeSession(execute=execute)
    except ValueError as exc:
        raise OSError(str(exc)) from exc

    preview = None
    if debug:
        from .preview import Preview

        preview = Preview(stop, profile=session.profile)

    count = 0
    tracker = HandTracker()
    extractor = FeatureExtractor(window_ms=session.settings.window_ms)
    try:
        with Camera(index) as camera, HandDetector() as detector, session:
            while running:
                frame = camera.read()
                timestamp_ms, observations = detector.detect(frame)
                hands = tracker.update(timestamp_ms, observations)
                aspect_ratio = frame.shape[1] / frame.shape[0]
                features = extractor.extract_frame(
                    timestamp_ms, hands, aspect_ratio=aspect_ratio
                )
                status = session.update(timestamp_ms, features)
                count += 1
                if count == 1:
                    height, width = frame.shape[:2]
                    print(f"Камера /dev/video{index}, {width}×{height}", flush=True)
                    print("FOMT LIVE" if execute else "FOMT PREVIEW", flush=True)
                    if "NOTIFY_SOCKET" in os.environ:
                        subprocess.run(["systemd-notify", "--ready"], check=True)

                if preview:
                    preview.show(frame, hands, features, timestamp_ms, status)
    except OSError:
        if running:  # Сигнал остановки может прервать чтение кадра.
            raise
    finally:
        if preview:
            preview.close()
        print(f"Получено кадров: {count}")
