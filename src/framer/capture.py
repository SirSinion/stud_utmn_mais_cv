import os
import signal
import subprocess

from detector.hand_detector import HandDetector
from features.extractor import FeatureExtractor
from tracking.hand_tracker import HandTracker

from .camera import Camera


def capture(index: int, debug: bool) -> None:
    running = True

    def stop(*_) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    preview = None
    if debug:
        from .preview import Preview

        preview = Preview(stop)

    count = 0
    tracker = HandTracker()
    extractor = FeatureExtractor()
    try:
        with Camera(index) as camera, HandDetector() as detector:
            while running:
                frame = camera.read()
                timestamp_ms, observations = detector.detect(frame)
                hands = tracker.update(timestamp_ms, observations)
                aspect_ratio = frame.shape[1] / frame.shape[0]
                features = extractor.extract_frame(
                    timestamp_ms, hands, aspect_ratio=aspect_ratio
                )
                count += 1
                if count == 1:
                    height, width = frame.shape[:2]
                    print(f"Камера /dev/video{index}, {width}×{height}", flush=True)
                    if "NOTIFY_SOCKET" in os.environ:
                        subprocess.run(["systemd-notify", "--ready"], check=True)

                if preview:
                    preview.show(frame, hands, features, timestamp_ms)
    except OSError:
        if running:  # Сигнал остановки может прервать чтение кадра.
            raise
    finally:
        if preview:
            preview.close()
        print(f"Получено кадров: {count}")
