"""Supplied gripper camera utilities for image capture, colour detection, lens calibration, and pose estimation from the A3 marker board.

    from scaffold.camera import Camera, find_ball, load_lens, undistort, camera_mount, board_pose

    cam = Camera()                  # opens the camera (CAMERA_PORT in .env, or found by itself) at 640x480
    img = cam.picture()             # a fresh picture (BGR, as the camera sends it: upside down)
    ball = find_ball(img)           # (u, v, radius) in pixels, or None
    K, dist = load_lens()           # out/lens.json from python -m scaffold.calibrate_lens
    u0, v0 = undistort(u, v, K, dist)   # the pixel a perfect (pinhole) lens would have given
    T = board_pose(img, K, dist)    # the camera's true pose in Frame B, from the A3 sheet (or None)
    p = ball_position(T_cam, u0, v0, K, z)   # where the line of sight through (u0, v0) meets the height z, Frame B

Pictures stay upside down (the camera sits upside down on the holder); every number here is for the picture as
sent, so do not turn it before measuring. show() turns a copy the right way up for looking at.

Needs OpenCV: python3 -m pip install opencv-python   (Windows: python -m pip install opencv-python)
"""
from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError as e:                    # a clear message instead of a traceback
    raise SystemExit("OpenCV is missing. Type:  python3 -m pip install opencv-python   "
                     "(Windows: python -m pip install opencv-python)") from e

from scaffold.config import OUT, ROOT

CAMERA_BAUD = 230_400
MARK = b"MACM"
HEAD = struct.Struct("<4sIIHH")             # marker, payload length, frame number, width, height (0, 0: a status message)
SETTLE = 5                                   # pictures to skip after opening (the first are green and banded)

# Ball colours, as hue, saturation and brightness ranges (OpenCV: hue 0..179). Yellow is the default target.
COLOURS = {"yellow": ((20, 90, 90), (35, 255, 255)), "blue": ((100, 120, 25), (130, 255, 200))}
MIN_AREA = 1500                              # pixels, at 640x480: smaller patches are not the ball
MIN_BRIGHT = 150                             # mean brightness (V of 255) a patch needs: the ball is bright (220+), while
                                             # the sheet's dark squares can pass the colour test under warm light (100)

# Reference camera calibration used as a fallback.
DEFAULT_LENS = {"K": [[559.7, 0.0, 306.9], [0.0, 557.0, 259.3], [0.0, 0.0, 1.0]],
                "dist": [-0.101, 0.181, 0.0, 0.0, 0.0]}
LENS_FILE = OUT / "lens.json"

# The A3 work sheet (tools/visual_servo/make_charuco_a3.py): 24 x 8 squares of 15 mm, markers 11 mm,
# DICT_4X4_250 ids 50 to 145, far-left corner at Frame B (-180, 180), on the mat at z = -13.
_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
SHEET = cv2.aruco.CharucoBoard((24, 8), 15.0, 11.0, _DICT, np.arange(50, 146))
SHEET_X0, SHEET_Y0, MAT_Z = -180.0, 180.0, -13.0
# The A4 lens board (make_charuco.py): 8 x 6 squares of 15 mm, markers 11 mm, DICT_4X4_50, ids 0 to 23.
LENS_BOARD = cv2.aruco.CharucoBoard((8, 6), 15.0, 11.0, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def _find_port() -> str:
    """CAMERA_PORT from .env, or the one CH340 USB port that is not the arm's."""
    port = os.environ.get("CAMERA_PORT", "").strip()
    if port:
        return port
    from serial.tools import list_ports
    arm = os.environ.get("ARM_PORT", "").strip()
    ch340 = [p.device for p in list_ports.comports() if p.vid == 0x1A86 and p.device != arm]
    if len(ch340) == 1:
        return ch340[0]
    found = ", ".join(f"{p.device} ({p.description})" for p in list_ports.comports() if p.vid is not None)
    raise SystemExit("Cannot tell which USB port is the camera. Add a line CAMERA_PORT=<port> to your .env file. "
                     f"Ports found: {found or 'none'}. Unplug the camera to see which one disappears.")


class Camera:
    """The camera over its USB-C cable (supplied serial firmware, loaded with python -m scaffold.flash_camera)."""

    def __init__(self, port: str | None = None, size_640: bool = True):
        import serial
        self.sp = serial.Serial()
        self.sp.port, self.sp.baudrate, self.sp.timeout = port or _find_port(), CAMERA_BAUD, 0.2
        # Leave the reset lines off: switching them can restart the camera into its loader (no pictures)
        # until the cable is replugged.
        self.sp.dtr = False
        self.sp.rts = False
        self.sp.open()
        if hasattr(self.sp, "set_buffer_size"):          # Windows: its 4 kB default drops bytes while the arm moves
            try:
                self.sp.set_buffer_size(rx_size=1 << 20)
            except Exception:
                pass
        self.buf = bytearray()
        if size_640:
            # Opening the port restarts the camera, and commands sent while it starts up are lost: wait for its
            # first picture. Then wide view off, or a 640x480 request comes back as 320x240.
            self._next(wait=5.0)
            for _ in range(4):                           # ask until a full-size picture arrives
                self._send("w", 0); time.sleep(0.5); self._send("r", 4); t0 = time.time()
                while time.time() - t0 < 5.0:
                    img = self._next()
                    if img is not None and img.shape[:2] == (480, 640):
                        break
                else:
                    continue
                break
        for _ in range(SETTLE):
            self._next()

    def _send(self, cmd: str, value: int) -> None:
        self.sp.write(bytes([ord(cmd), value & 0xFF]))

    def _next(self, wait: float = 6.0):
        """The next picture as a BGR image, or None after `wait` seconds with nothing (a 640x480 picture takes
        about 1.7 s to arrive over the cable)."""
        t0 = time.time()
        while time.time() - t0 < wait:
            self.buf += self.sp.read(max(1, self.sp.in_waiting))
            i = self.buf.find(MARK)
            if i < 0:
                del self.buf[: max(0, len(self.buf) - 3)]
                continue
            del self.buf[:i]
            if len(self.buf) < HEAD.size:
                continue
            _, n, _, w, h = HEAD.unpack_from(self.buf)
            if n > 400_000 or w > 1600 or h > 1200:
                del self.buf[:4]
                continue
            if len(self.buf) < HEAD.size + n:
                continue
            payload = bytes(self.buf[HEAD.size: HEAD.size + n]); del self.buf[: HEAD.size + n]
            k = payload.find(MARK)
            if k >= 0:                                   # bytes were lost: the next picture's header is inside this one
                self.buf[0:0] = payload[k:]              # read on from that header, and drop this picture
                continue
            if w and payload[:2] == b"\xff\xd8" and payload[-2:] != b"\xff\xd9":
                continue                                 # a picture cut short: not whole
            if w and payload[:2] == b"\xff\xd8":
                img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
        return None

    def picture(self, skip: int = 2) -> np.ndarray:
        """A fresh picture: skips `skip` pictures first, because each arrives about half a second after it was
        taken, so the arm must have stopped before the one you keep. Raises SystemExit if none arrives."""
        self.sp.reset_input_buffer(); self.buf.clear()   # drop what arrived while the program was not reading
        img = None
        for _ in range(skip + 1):
            img = self._next()
        if img is None:
            raise SystemExit("No picture from the camera. Unplug its cable, plug it back in, and run again.")
        if img.shape[:2] != (480, 640):
            raise SystemExit(f"The camera sends {img.shape[1]}x{img.shape[0]}, not 640x480. Unplug and replug it.")
        return img

    def close(self) -> None:
        self.sp.close()


def find_ball(img: np.ndarray, colour: str = "yellow"):
    """The largest roughly round patch of the ball's colour: (u, v, radius) in pixels, or None.

    u is the column from the left, v the row from the top. The centre is the middle of the patch's box; a patch
    that touches the picture's edge is skipped (part of the ball is cut off, so its middle is unknown)."""
    lo, hi = COLOURS[colour]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, lo, hi)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    H, W = m.shape
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < MIN_AREA or not 0.6 < h / w < 1.6:
            continue
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        if hsv[y:y + h, x:x + w, 2][lab[y:y + h, x:x + w] == i].mean() < MIN_BRIGHT:
            continue
        if best is None or area > best[3]:
            best = (x + w / 2, y + h / 2, max(w, h) / 2, area)
    return None if best is None else best[:3]


def load_lens():
    """K (3x3) and the lens-bending numbers, from out/lens.json, or reference calibration with a warning."""
    if LENS_FILE.exists():
        d = json.loads(LENS_FILE.read_text())
    else:
        print("Note: no out/lens.json yet, using the reference camera calibration. "
              "Run python -m scaffold.calibrate_lens --arm for your own.")
        d = DEFAULT_LENS
    return np.array(d["K"], float), np.array(d["dist"], float).reshape(1, -1)


def undistort(u: float, v: float, K: np.ndarray, dist: np.ndarray):
    """The pixel (u, v) moved to where a perfect pinhole camera with the same K would have put it."""
    p = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, dist, P=K).ravel()
    return float(p[0]), float(p[1])


def camera_mount(px: float, py: float, pz: float, angle_deg: float) -> np.ndarray:
    """4T_cam: the camera frame in frame 4, from the lens centre's position (px, py, pz) in frame 4, in mm, and
    the angle between the camera's line of view and x4 (towards -y4; holder v3 is designed for 40 deg).

    Camera frame (OpenCV's): z_cam out of the lens along the line of view, x_cam along the picture's rows, y_cam
    down its columns. On this holder x_cam lies along z4 (checked against the board, 3 Nov 2026)."""
    a = np.radians(angle_deg)
    z = np.array([np.cos(a), -np.sin(a), 0.0])
    x = np.array([0.0, 0.0, 1.0])
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, (px, py, pz)
    return T


def line_of_sight(u: float, v: float, K: np.ndarray) -> np.ndarray:
    """The unit direction, in the camera frame, of the line from the lens through pixel (u, v) (already corrected
    for lens bending). Pinhole model: a point at (X, Y, Z) in the camera frame appears at u = cx + fx X / Z,
    v = cy + fy Y / Z, so the line's direction is ((u - cx) / fx, (v - cy) / fy, 1)."""
    d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    return d / np.linalg.norm(d)


def ball_position(T_cam: np.ndarray, u: float, v: float, K: np.ndarray, z: float) -> np.ndarray:
    """The point (x, y, z) in Frame B where the line of sight through pixel (u, v) meets the height z.

    T_cam is the camera's pose in Frame B (your camera_pose()). The line starts at the lens, T_cam[:3, 3], and runs
    along T_cam[:3, :3] @ line_of_sight(u, v, K); one picture gives a direction only, so the known height z of the
    ball's centre fixes how far along the line the ball is."""
    o = T_cam[:3, 3]
    d = T_cam[:3, :3] @ line_of_sight(u, v, K)
    return o + (z - o[2]) / d[2] * d


def sheet_to_B(p) -> tuple:
    """A3 sheet coordinates (mm: x along the rows, y down the sheet towards the arm) to Frame B."""
    return (SHEET_X0 + p[0], SHEET_Y0 - p[1], MAT_Z)


def board_pose(img: np.ndarray, K: np.ndarray, dist: np.ndarray, need: int = 6):
    """The camera's pose in Frame B (4x4) from the A3 sheet's markers in the picture, or None if fewer than
    `need` markers show. The observation can be compared with the estimated camera pose."""
    det = cv2.aruco.ArucoDetector(_DICT)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    obj_pts = {int(i): o for i, o in zip(SHEET.getIds().ravel(), SHEET.getObjPoints())}
    keep = [(c, int(i)) for c, i in zip(corners, ids.ravel()) if int(i) in obj_pts]
    if len(keep) < need:
        return None
    obj = np.array([sheet_to_B(q) for _, i in keep for q in obj_pts[i]], np.float64)
    px = np.vstack([c.reshape(-1, 2) for c, _ in keep]).astype(np.float64)
    _, rv, tv = cv2.solvePnP(obj, px, K, dist)
    R, _ = cv2.Rodrigues(rv)
    T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = (-R.T @ tv).ravel()
    return T


def show(img: np.ndarray, name: str, ball=None, text: str | None = None) -> Path:
    """Save a copy of the picture, the right way up, with the ball marked, to out/<name>.jpg; return the path."""
    im = img.copy()
    if ball is not None:
        u, v, r = ball
        cv2.circle(im, (int(u), int(v)), int(r), (255, 0, 255), 2)
        cv2.drawMarker(im, (int(u), int(v)), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
    im = cv2.rotate(im, cv2.ROTATE_180)
    if text:
        cv2.rectangle(im, (0, 0), (640, 30), (0, 0, 0), -1)
        cv2.putText(im, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    #path = OUT / f"{name}.jpg"
    #cv2.imwrite(str(path), im)
    #return path

    path = OUT / f"{name}.jpg"

    # OpenCV 将图片编码为 JPEG，Python 负责写入 Windows 路径。
    ok, jpeg = cv2.imencode(".jpg", im)
    if not ok:
        raise OSError("图片编码失败，无法保存 JPEG")

    path.write_bytes(jpeg.tobytes())
    print(f"图片已保存：{path.resolve()}")
    return path


if __name__ == "__main__":                       # python -m scaffold.camera: one picture, the ball if seen
    cam = Camera(); img = cam.picture(); cam.close()
    b = find_ball(img)
    print("ball at pixel", None if b is None else tuple(round(x, 1) for x in b), "->", show(img, "camera_check", b))
