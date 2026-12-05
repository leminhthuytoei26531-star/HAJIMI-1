"""Estimate lens parameters using the calibration board. Supplied camera utility.

    python3 -m scaffold.calibrate_lens                 # 90 s of pictures, then the lens numbers into out/lens.json
    python3 -m scaffold.calibrate_lens --name straight # a trial run saved as out/lens_straight.json (not used later)
    python3 -m scaffold.calibrate_lens --seconds 60
    python3 -m scaffold.calibrate_lens --arm           # the arm moves the camera over the A3 marker board

Hold the A4 lens board (glued flat on card) 10 to 20 cm in front of the camera. A window shows what the camera
sees and how many corners it found; a picture is kept every 1.5 s when at least 8 corners show. Move the board
slowly: straight on, then tilted left, right, top away and bottom away (up to about 45 deg), nearer and further,
and through every corner of the picture. Press q to finish early.
The result: the focal length f (pixels), the picture centre, the lens-bending numbers, each with its uncertainty,
and the fit (how far the corners land from where the numbers put them, in pixels).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import cv2

from scaffold.camera import LENS_BOARD, SHEET, Camera
from scaffold.config import OUT


# The arm's 30 views of the A3 marker board: joint angles from the zero pose (base, shoulder, elbow, wrist), deg.
# Planned for the reference arm (tools/visual_servo/cal640/plan_selfcal.py) with the jaw tips 45 to 95 mm up and the
# gripper tilted 8 to 28 deg; on 4 Nov they gave f = 556 +- 2 px against 560 +- 3 px from the handheld board.
ARM_POSES = [(0.0, 11.5, 85.5, -55.0), (10.3, 16.5, 83.3, -60.1), (-5.2, 23.4, 81.7, -58.9), (-15.3, 25.1, 60.6, -78.3), (-33.7, 12.5, 69.8, -77.7), (-12.1, 36.7, 60.0, -55.3), (-26.6, 29.9, 79.9, -42.2), (12.1, 36.7, 60.0, -55.3), (23.2, 49.3, 48.6, -54.1), (26.6, 28.9, 43.7, -79.4), (31.0, 45.6, 35.7, -90.8), (22.6, 48.2, 24.4, -91.3), (13.0, 63.8, 13.8, -90.3), (0.0, 55.8, 13.0, -91.2), (-8.1, 68.2, 7.3, -88.5), (-19.7, 68.7, 8.4, -83.0), (-14.0, 56.3, 26.3, -89.3), (0.0, 49.5, 38.2, -84.2), (8.8, 31.4, 29.9, -90.7), (-8.8, 31.4, 29.9, -90.7), (-22.6, 28.8, 33.8, -89.4), (-28.6, 48.4, 32.0, -87.6), (5.2, 17.5, 54.0, -88.5), (18.4, 1.0, 73.1, -85.9), (33.7, 11.9, 79.7, -68.4), (40.6, -5.3, 71.9, -89.4), (14.0, -21.3, 87.3, -86.0), (-6.3, -3.2, 77.2, -86.0), (-14.0, -21.3, 87.3, -86.0), (-35.5, -18.1, 85.2, -84.9)]


def arm_pictures(cam):
    """Move the arm through ARM_POSES and return the A3 sheet's corners seen at each (object points, image points)."""
    from app.forward_kinematics import joint_to_servo
    from scaffold.arm import LIMITS, Arm, JointAngles, ServoAngles
    det = cv2.aruco.CharucoDetector(SHEET)
    chess = SHEET.getChessboardCorners()
    obj, img_pts = [], []
    arm = Arm()
    try:
        for k, q in enumerate(ARM_POSES, 1):
            s0 = np.array(list(arm.read().as_dict().values()))
            s1 = joint_to_servo(JointAngles(*q, 10)).as_dict()
            held = []
            for n in ("base", "shoulder", "elbow", "wrist"):     # arms differ: keep each joint inside its range
                lo, hi = LIMITS[n]
                v = min(hi - 2.0, max(lo + 2.0, s1[n]))
                if v != s1[n]:
                    held.append(f"{n} {v - s1[n]:+.1f} deg")
                s1[n] = v
            s1 = np.array(list(s1.values()))
            for i in range(1, 31):                       # 1.5 s to the next pose
                arm.move(ServoAngles(*(s0 + (s1 - s0) * i / 30))); time.sleep(0.05)
            time.sleep(0.8)                              # the arm stops shaking
            im = cam.picture(skip=2)
            cc, ids, _, _ = det.detectBoard(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            n = 0 if ids is None else len(ids)
            if n >= 8:
                obj.append(np.array([chess[i] for i in ids.ravel()], np.float32))
                img_pts.append(cc.reshape(-1, 2).astype(np.float32))
            note = f" (held inside its servo range: {', '.join(held)})" if held else ""
            print(f"view {k:2d} of {len(ARM_POSES)}: {n} corners{note}", flush=True)
    finally:
        arm.close()
    return obj, img_pts


def solve(obj, img_pts, name: str) -> int:
    """Fit the lens numbers to the corners kept, print them and save out/lens.json (or lens_<name>.json)."""
    if len(obj) < 12:
        print(f"Only {len(obj)} pictures kept: at least 12 are needed. Hold the board nearer and run again.")
        return 1
    K0 = np.array([[550.0, 0, 320], [0, 550.0, 240], [0, 0, 1]])
    flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 | cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, dist, rv, tv, sd, _, per = cv2.calibrateCameraExtended(obj, img_pts, (640, 480), K0, None, flags=flags)
    s = sd.ravel()
    tilts = [np.degrees(np.arccos(abs(cv2.Rodrigues(r)[0][2, 2]))) for r in rv]
    print(f"\n{len(obj)} pictures, board tilted {min(tilts):.0f} to {max(tilts):.0f} deg, fit {rms:.2f} px")
    print(f"  focal length f   {K[0, 0]:.1f} ± {s[0]:.1f} px across, {K[1, 1]:.1f} ± {s[1]:.1f} px down")
    print(f"  picture centre   ({K[0, 2]:.1f} ± {s[2]:.1f}, {K[1, 2]:.1f} ± {s[3]:.1f}) px")
    print(f"  lens bending     k1 {dist[0, 0]:+.3f} ± {s[4]:.3f}, k2 {dist[0, 1]:+.3f} ± {s[5]:.3f}")
    path = OUT / (f"lens_{name}.json" if name else "lens.json")
    path.write_text(json.dumps({"K": K.tolist(), "dist": dist.ravel().tolist(), "fit_px": rms, "pictures": len(obj),
                                "sd": s[:6].tolist(), "tilt_deg": [min(tilts), max(tilts)],
                                "when": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    print("saved", path)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--name", default="", help="save as out/lens_<name>.json instead of out/lens.json")
    ap.add_argument("--arm", action="store_true", help="the arm moves the camera over the A3 marker board")
    a = ap.parse_args()
    if a.arm:
        print("The arm visits 30 poses over the A3 work sheet (about 4 minutes). Keep the sheet clear and hands away.")
        cam = Camera()
        try:
            obj, img_pts = arm_pictures(cam)
        finally:
            cam.close()
        return solve(obj, img_pts, a.name)
    det = cv2.aruco.CharucoDetector(LENS_BOARD)
    chess = LENS_BOARD.getChessboardCorners()
    cam = Camera()
    obj, img_pts, last, t0 = [], [], 0.0, time.time()
    print(f"Taking pictures for {a.seconds:.0f} s. Move the board slowly.")
    try:
        while time.time() - t0 < a.seconds:
            im = cam.picture(skip=0)
            cc, ids, _, _ = det.detectBoard(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            n = 0 if ids is None else len(ids)
            kept = False
            if n >= 8 and time.time() - last > 1.5:
                obj.append(np.array([chess[i] for i in ids.ravel()], np.float32))
                img_pts.append(cc.reshape(-1, 2).astype(np.float32)); last = time.time(); kept = True
            view = cv2.rotate(im, cv2.ROTATE_180)
            cv2.putText(view, f"corners {n}   kept {len(obj)}   {a.seconds - (time.time() - t0):.0f} s left",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if kept else (0, 200, 255), 2)
            cv2.imshow("lens calibration (q to finish)", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.close(); cv2.destroyAllWindows()
    return solve(obj, img_pts, a.name)


if __name__ == "__main__":
    raise SystemExit(main())
