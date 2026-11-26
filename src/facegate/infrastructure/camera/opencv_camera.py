"""Adaptador de cámara OpenCV con soporte DirectShow en Windows y lector HTTP MJPEG sin lag."""

from __future__ import annotations

import sys
from typing import Iterator, Optional

import cv2
import numpy as np
import requests


class _HttpMjpegStream:
    """Lector liviano de streams HTTP MJPEG (ideal para ESP32-CAM sin bloqueos de FFmpeg)."""

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self.timeout = timeout
        self._response: Optional[requests.Response] = None
        self._chunks: Optional[Iterator[bytes]] = None
        self._buffer = bytearray()

    def open(self) -> None:
        resp = requests.get(self.url, stream=True, timeout=self.timeout)
        if resp.status_code != 200:
            resp.close()
            raise RuntimeError(
                f"La cámara HTTP '{self.url}' respondió con HTTP {resp.status_code}. "
                "Revisá http://192.168.4.1/health para ver si la cámara OV2640 inició bien."
            )
        self._response = resp
        self._chunks = resp.iter_content(chunk_size=4096)
        self._buffer.clear()

    def is_opened(self) -> bool:
        return self._response is not None and self._chunks is not None

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._chunks is None:
            return False, None
        try:
            for chunk in self._chunks:
                if not chunk:
                    continue
                self._buffer.extend(chunk)
                # Buscar inicio (FFD8) y fin (FFD9) de frame JPEG
                start = self._buffer.find(b"\xff\xd8")
                if start == -1:
                    if len(self._buffer) > 65536:
                        self._buffer.clear()
                    continue
                if start > 0:
                    del self._buffer[:start]

                end = self._buffer.find(b"\xff\xd9", 2)
                if end != -1:
                    jpg_bytes = bytes(self._buffer[: end + 2])
                    del self._buffer[: end + 2]
                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        return True, frame
        except Exception:
            return False, None
        return False, None

    def release(self) -> None:
        if self._response is not None:
            try:
                self._response.close()
            except Exception:
                pass
            self._response = None
        self._chunks = None
        self._buffer.clear()


class OpenCVCamera:
    """Implementación de CameraPort: webcam local (cv2.VideoCapture) o stream HTTP MJPEG (ESP32-CAM)."""

    def __init__(
        self,
        index: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        use_dshow_windows: bool = True,
        flip_horizontal: bool = True,
    ) -> None:
        if isinstance(index, str) and index.strip().isdigit():
            self.index: int | str = int(index.strip())
        else:
            self.index = index.strip() if isinstance(index, str) else index
        self.width = width
        self.height = height
        self.fps = fps
        self.use_dshow_windows = use_dshow_windows
        self.flip_horizontal = flip_horizontal
        self._cap: Optional[cv2.VideoCapture] = None
        self._http_stream: Optional[_HttpMjpegStream] = None

    @property
    def is_network_stream(self) -> bool:
        return isinstance(self.index, str)

    @property
    def is_http_stream(self) -> bool:
        return isinstance(self.index, str) and self.index.lower().startswith(("http://", "https://"))

    def open(self) -> None:
        if self.is_opened():
            return

        if self.is_http_stream:
            stream = _HttpMjpegStream(str(self.index), timeout=5.0)
            stream.open()
            self._http_stream = stream
            return

        cap: Optional[cv2.VideoCapture] = None
        if not self.is_network_stream and sys.platform.startswith("win") and self.use_dshow_windows:
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = None

        if cap is None:
            cap = cv2.VideoCapture(self.index)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"No se pudo abrir la cámara en '{self.index}'. "
                "Verifique que esté conectada, accesible en red y libre."
            )

        if self.is_network_stream:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
            cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        self._cap = cap

    def is_opened(self) -> bool:
        if self._http_stream is not None:
            return self._http_stream.is_opened()
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._http_stream is not None:
            ok, frame = self._http_stream.read()
        elif self._cap is not None and self._cap.isOpened():
            ok, frame = self._cap.read()
        else:
            return False, None

        if not ok or frame is None:
            return False, None
        if self.flip_horizontal:
            frame = cv2.flip(frame, 1)
        return True, frame

    def release(self) -> None:
        if self._http_stream is not None:
            self._http_stream.release()
            self._http_stream = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "OpenCVCamera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
