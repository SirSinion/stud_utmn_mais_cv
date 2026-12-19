import cv2


class Camera:
    def __init__(self, index: int = 0):
        self.index = index
        self._capture = cv2.VideoCapture()

    def __enter__(self):
        if not self._capture.open(self.index, cv2.CAP_V4L2):
            raise OSError(f"Не удалось открыть /dev/video{self.index}")
        return self

    def read(self) -> cv2.typing.MatLike:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise OSError(f"Не удалось получить кадр с /dev/video{self.index}")
        return frame

    def __exit__(self, exc_type, exc_value, traceback):
        self._capture.release()
