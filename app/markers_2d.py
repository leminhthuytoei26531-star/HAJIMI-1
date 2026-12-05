"""Marker positions for the planar work surface. Supplied geometry.

Each ArUco marker ID maps to a centre (x, y) in the arm's base frame, in
millimetres. The base axis is centred 105 mm above the bottom edge.
The larger board extends the standard pattern (IDs 52 to 145) with IDs
146 to 225 beside the base.

MARKERS maps IDs to centres and marker_corners returns four corners in
detector order. board_pose_2d estimates the camera pose from one image.
"""
from __future__ import annotations

import cv2
import numpy as np

from scaffold.camera import MAT_Z

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
MARKER_SIZE = 11.0     # each marker is an 11 mm square, centred in a 15 mm square of the sheet

# marker id: (x, y) of its centre in Frame B, mm; one line per row of the sheet, far row first
MARKERS = {
    52: (-97.5, 172.5), 53: (-67.5, 172.5), 54: (-37.5, 172.5), 55: (-7.5, 172.5), 56: (22.5, 172.5), 57: (52.5, 172.5), 58: (82.5, 172.5), 59: (112.5, 172.5),
    64: (-112.5, 157.5), 65: (-82.5, 157.5), 66: (-52.5, 157.5), 67: (-22.5, 157.5), 68: (7.5, 157.5), 69: (37.5, 157.5), 70: (67.5, 157.5), 71: (97.5, 157.5),
    76: (-97.5, 142.5), 77: (-67.5, 142.5), 78: (-37.5, 142.5), 79: (-7.5, 142.5), 80: (22.5, 142.5), 81: (52.5, 142.5), 82: (82.5, 142.5), 83: (112.5, 142.5),
    88: (-112.5, 127.5), 89: (-82.5, 127.5), 90: (-52.5, 127.5), 91: (-22.5, 127.5), 92: (7.5, 127.5), 93: (37.5, 127.5), 94: (67.5, 127.5), 95: (97.5, 127.5),
    100: (-97.5, 112.5), 101: (-67.5, 112.5), 102: (-37.5, 112.5), 103: (-7.5, 112.5), 104: (22.5, 112.5), 105: (52.5, 112.5), 106: (82.5, 112.5), 107: (112.5, 112.5),
    112: (-112.5, 97.5), 113: (-82.5, 97.5), 114: (-52.5, 97.5), 115: (-22.5, 97.5), 116: (7.5, 97.5), 117: (37.5, 97.5), 118: (67.5, 97.5), 119: (97.5, 97.5),
    124: (-97.5, 82.5), 125: (-67.5, 82.5), 126: (-37.5, 82.5), 127: (-7.5, 82.5), 128: (22.5, 82.5), 129: (52.5, 82.5), 130: (82.5, 82.5), 131: (112.5, 82.5),
    136: (-112.5, 67.5), 137: (-82.5, 67.5), 138: (-52.5, 67.5), 139: (-22.5, 67.5), 140: (7.5, 67.5), 141: (37.5, 67.5), 142: (67.5, 67.5), 143: (97.5, 67.5),
    146: (-97.5, 52.5), 147: (-67.5, 52.5), 152: (82.5, 52.5), 153: (112.5, 52.5),
    154: (-112.5, 37.5), 155: (-82.5, 37.5), 160: (67.5, 37.5), 161: (97.5, 37.5),
    162: (-97.5, 22.5), 163: (-67.5, 22.5), 168: (82.5, 22.5), 169: (112.5, 22.5),
    170: (-112.5, 7.5), 171: (-82.5, 7.5), 176: (67.5, 7.5), 177: (97.5, 7.5),
    178: (-97.5, -7.5), 179: (-67.5, -7.5), 184: (82.5, -7.5), 185: (112.5, -7.5),
    186: (-112.5, -22.5), 187: (-82.5, -22.5), 192: (67.5, -22.5), 193: (97.5, -22.5),
    194: (-97.5, -37.5), 195: (-67.5, -37.5), 200: (82.5, -37.5), 201: (112.5, -37.5),
    202: (-112.5, -52.5), 203: (-82.5, -52.5), 208: (67.5, -52.5), 209: (97.5, -52.5),
    210: (-97.5, -67.5), 211: (-67.5, -67.5), 216: (82.5, -67.5), 217: (112.5, -67.5),
    218: (-112.5, -82.5), 219: (-82.5, -82.5), 224: (67.5, -82.5), 225: (97.5, -82.5),
}


def marker_corners(i: int, z: float = MAT_Z) -> np.ndarray:
    """Marker i's four corners in Frame B (4 x 3, mm): far-left, far-right, near-right, near-left, as seen from behind
    the arm. This is the order the ArUco detector gives a marker's corners in the picture."""
    x, y = MARKERS[i]
    h = MARKER_SIZE / 2
    return np.array([(x - h, y + h, z), (x + h, y + h, z), (x + h, y - h, z), (x - h, y - h, z)])


def board_pose_2d(img: np.ndarray, K: np.ndarray, dist: np.ndarray, z: float = MAT_Z, need: int = 6):
    """The camera's pose in Frame B (4x4) from the 2D sheet's markers in the picture, or None if fewer than `need`
    markers show. z is the sheet's height in Frame B."""
    det = cv2.aruco.ArucoDetector(DICT)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    keep = [(c, int(i)) for c, i in zip(corners, ids.ravel()) if int(i) in MARKERS]
    if len(keep) < need:
        return None
    obj = np.vstack([marker_corners(i, z) for _, i in keep]).astype(np.float64)
    px = np.vstack([c.reshape(-1, 2) for c, _ in keep]).astype(np.float64)
    _, rv, tv = cv2.solvePnP(obj, px, K, dist)
    R, _ = cv2.Rodrigues(rv)
    T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = (-R.T @ tv).ravel()
    return T
