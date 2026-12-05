"""Vision-guided picking with the gripper camera.

Set CAMERA_MOUNT and WRIST_ERROR for the arm in use.

    python -m app.camera test   # check the geometry and motion math offline
    python -m app.camera check  # compare estimated camera poses with the marker board
    python -m app.camera look   # report the ball position
    python -m app.camera pick   # pick a ball using the camera observation

The look command can also use --picture and --q with a saved frame and its joint angles.
"""
from __future__ import annotations

import argparse
import dataclasses
import time

import numpy as np

from app.forward_kinematics import A4, DH, X, Z, fk, joint_to_servo
from app.inverse_kinematics import ik, within_limits
from app.jacobian_jog import DT, SPEED, guarded_step, tip
from scaffold.arm import LIMITS, Arm, JointAngles, ServoAngles
from scaffold.camera import Camera, ball_position, board_pose, camera_mount, find_ball, load_lens, show, undistort
from scaffold.jog_window import straight_line

# Lens centre in frame 4 (px, py, pz in mm) and the mounting angle from x4 in degrees.
CAMERA_MOUNT = (72.0, 30.0, 4.0, 40.0)                   # (px, py, 0.0, 40.0)

# Rotation correction about the wrist axis in degrees, estimated from the marker board.
WRIST_ERROR = 2.5

# Given: the ball and the gripper commands.
STANDS = {"25": 22.1, "15": 12.1}       # the ball's centre in Frame B on each stand, mm (2024 CAD: 35.1 and
                                         # 25.1 mm above the sheet, which is 13 mm below Frame B's origin). Use 25; the
                                         # 35 mm stand needs the wrist past its servo range at the side places
BALL_R = 11.0                            # the ball's radius, mm
GRIPPER_OPEN = 10
GRIP_BALL = 92                           # lower it a little if the gripper servo strains on the ball

# Correct a repeatable jaw offset (x, y, z in mm, Frame B).
AIM = (0.0, 0.0, 0.0)

GRIP_POINT = (95.0, 5.5)                 # where the jaws hold the ball, in frame 4 (mm), measured on the reference arm
CLEAR = 5.0                              # jaw tips this far above the ball's top before and after the grasp, mm
VIEW_Q = (0.0, 14.1, 81.7, -64.2)        # the view pose: jaw tips about (0, 110, 60), gripper tilted 20 deg
# Board observations keep each servo at least 20 deg from its range end. A servo near the
# end of its travel stops in a different place each time (5 Nov: the old poses had the wrist within 2 deg of its end).
CHECK_Q = [(-25.0, 15.0, 65.0, -65.0), (0.0, 35.0, 65.0, -65.0), (25.0, 45.0, 30.0, -60.0)]
REPEAT_MM, REPEAT_DEG = 5.0, 3.0       # check visits each pose twice: a sound arm comes back within 1 to 3 mm; a loose
                                         # joint gave 10 to 22 mm and 5 to 12 deg (observed on a loose joint)


# ---------------------------------------------------------------- Camera transform
def base_to_frame4(q: JointAngles) -> np.ndarray:
    """Return the 4x4 transform from Frame B to frame 4 (the wrist), for the joint angles q in degrees.

    The forward kinematics chain without the tool transform uses link i is Z(theta(i), d(i)) X(alpha(i), a(i)), d(i) and theta(i)
    from row i of DH, a(i) and alpha(i) from row i+1; link 4 is Z alone."""
    q = dataclasses.replace(q, wrist=q.wrist + WRIST_ERROR)  # 给wrist加上WRIST_ERROR，得到真实的wrist角度
    JointAngles_rad = np.radians([q.base, q.shoulder, q.elbow, q.wrist])
    T = np.eye(4)
    for i in range(4):
        theta = JointAngles_rad[i] + np.radians(DH[i][3])  # 输入的关节角度加上DH表中的零位角度
        d = DH[i][2]  
        a = DH[i + 1][0] if i < 3 else 0  # 下一行的a(i)值，最后一行没有下一行，所以为0
        alpha = np.radians(DH[i + 1][1]) if i < 3 else 0  # 下一行的α(i)值，最后一行没有下一行，所以为0
        T_link = Z(theta, d) @ X(alpha, a)
        T = T @ T_link
    frame_4 = T  # 取frame 4的完整变换矩阵，后续还要继续来得到相机的位姿
    return frame_4     


def camera_pose(q: JointAngles) -> np.ndarray:
    """Return the camera's pose in Frame B (4x4): BT_cam = BT_4(q) 4T_cam.

    4T_cam is camera_mount(*CAMERA_MOUNT). Add WRIST_ERROR to the wrist angle first: the real wrist turns that
    much farther than commanded."""
    frame_4 = base_to_frame4(q)
    T4_cam = camera_mount(*CAMERA_MOUNT)
    BT_cam = frame_4 @ T4_cam
    return BT_cam


# ---------------------------------------------------------------- Part 4: the pick plan
def grasp_tips(ball: np.ndarray) -> tuple:
    """Return the jaw-tip target (x, y, z) in Frame B for gripping the ball whose centre is at `ball` (given).

    The jaws hold the ball at the grip point, GRIP_POINT in frame 4: 5 mm up the jaws from the tips and 5.5 mm to
    the side along y4, which points away from the base when the gripper points down. So the tips go 5.5 mm back
    towards the base along the reach, and 7 mm below the ball's centre (grip point 2 mm below the centre).
    Add your AIM correction to x, y and z."""
    r = np.hypot(ball[0], ball[1])
    side = GRIP_POINT[1] / r                     # 5.5 mm along the reach, as a share of the reach
    drop = (A4 - GRIP_POINT[0]) + 2.0            # tips below the ball's centre
    return (float(ball[0] * (1 - side) + AIM[0]), float(ball[1] * (1 - side) + AIM[1]), float(ball[2] - drop + AIM[2]))


def plan_pick(ball: np.ndarray) -> list:
    """Return the pick's waypoints as a list of (jaw-tip target (x, y, z), gripper command), in order:
    above the ball with the jaws open, down to the grasp, close on the ball, and back up to the point above.

    "Above" is straight over the grasp point, with the jaw tips CLEAR mm above the ball's top (BALL_R above
    its centre)."""
    grasp = grasp_tips(ball)
    above = (grasp[0], grasp[1], ball[2] + BALL_R + CLEAR)
    return [(above, GRIPPER_OPEN), (grasp, GRIPPER_OPEN), (grasp, GRIP_BALL), (above, GRIP_BALL)]   


def move_straight(arm, q: JointAngles, target) -> JointAngles:
    """Move the jaw tips from where they are (joint angles q) to target in a straight line; return the final q.

    straight_line(q, target, guarded_step, tip, SPEED, DT), from scaffold/jog_window.py,
    uses guarded_step() and returns a list of (joint angles, joint rates, note), one per time step.
    Send each step's joint angles to the arm with go(arm, q). If a step is refused (its joint angles are None),
    stop with SystemExit and the step's note."""
    path = straight_line(q, target, guarded_step, tip, SPEED, DT)
    for step in path:
        q_step, _, note = step
        if q_step is None:
            raise SystemExit(f"move_straight: {note}")
        go(arm, q_step)
    return path[-1][0]  # return the final joint angles

# ---------------------------------------------------------------- provided: the runs
def joints(q, gripper) -> JointAngles:
    return JointAngles(*q, gripper)


def go(arm, q: JointAngles) -> None:
    """Send the joint angles q to the arm (one move; on the real arm, then wait one time step)."""
    s = joint_to_servo(q)
    if not within_limits(s):
        raise SystemExit(f"outside the servo limits: {s}")
    arm.move(s)
    if not getattr(arm, "sim", True):
        time.sleep(DT)


def inside_range(q: JointAngles, margin: float = 2.0) -> JointAngles:
    """q with each joint moved just inside its servo range on this arm: some arms cannot reach every check pose."""
    s = joint_to_servo(q).as_dict()
    d = {}
    for n in ("base", "shoulder", "elbow", "wrist"):
        lo, hi = LIMITS[n]
        d[n] = getattr(q, n) + min(hi - margin, max(lo + margin, s[n])) - s[n]
    return JointAngles(d["base"], d["shoulder"], d["elbow"], d["wrist"], q.gripper)


def move_joints(arm, q: JointAngles, seconds: float = 2.0) -> None:
    """Joint motion to q, spread over `seconds` (the servos alone would swing there in about half a second)."""
    s0 = np.array(list(arm.read().as_dict().values()))
    s1 = joint_to_servo(q)
    if not within_limits(s1):
        raise SystemExit(f"outside the servo limits: {s1}")
    s1 = np.array(list(s1.as_dict().values()))
    n = max(1, int(seconds / 0.05))
    for k in range(1, n + 1):
        arm.move(ServoAngles(*(s0 + (s1 - s0) * k / n))); time.sleep(0.05)


def look(arm, cam, K, dist, z, picture=None, q_view=VIEW_Q):
    """Find the ball from the view pose (or from a saved picture taken at q_view), its centre at height z.
    Return its centre in Frame B."""
    import cv2
    if picture:
        img = cv2.rotate(cv2.imread(picture), cv2.ROTATE_180)   # saved pictures are the right way up: turn back
    else:
        move_joints(arm, joints(q_view, GRIPPER_OPEN)); time.sleep(1.0)
        img = cam.picture(skip=3)
    b = find_ball(img)
    if b is None:
        show(img, "look"); raise SystemExit("no whole ball in the picture (out/look.jpg)")
    u, v = undistort(b[0], b[1], K, dist)
    ball = ball_position(camera_pose(joints(q_view, GRIPPER_OPEN)), u, v, K, z)
    print(f"the camera finds the ball's centre at x {ball[0]:.1f}, y {ball[1]:.1f}, z {ball[2]:.1f} mm "
          f"(pixel {b[0]:.0f}, {b[1]:.0f})")
    print("picture:", show(img, "look", b, f"ball at x {ball[0]:.0f}, y {ball[1]:.0f} mm"))
    return ball


def wrist_turn(q: JointAngles, T_chain: np.ndarray, T_sheet: np.ndarray) -> float:
    """How many degrees the sheet's camera is turned further about the wrist axis (z4) than your chain's."""
    R4 = base_to_frame4(dataclasses.replace(q, wrist=q.wrist + WRIST_ERROR))[:3, :3]
    a, b = R4.T @ T_chain[:3, 2], R4.T @ T_sheet[:3, 2]
    return float(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


def check(arm, cam, K, dist):
    """Part 3: at each check pose, the camera pose from your chain against the A3 sheet's. Every pose is visited
    twice: an arm with a loose joint does not come back to the same place, and its corrections would be noise."""
    poses = []
    for k, qv in enumerate(CHECK_Q, 1):
        q = inside_range(joints(qv, GRIPPER_OPEN))           # the chain below uses the pose the arm can reach
        if not np.allclose([q.base, q.shoulder, q.elbow, q.wrist], qv):
            print(f"pose {k}: outside this arm's servo range, so q = {np.round([q.base, q.shoulder, q.elbow, q.wrist], 1).tolist()}")
        poses.append(q)
    for q in poses:                                          # once through without pictures, so that both visits
        move_joints(arm, q); time.sleep(0.3)                 # below reach each pose from the same pose before it
    seen = {k: [] for k in range(1, len(poses) + 1)}
    for visit in (1, 2):
        for k, q in enumerate(poses, 1):
            move_joints(arm, q); time.sleep(1.0)
            img = cam.picture(skip=1); Tb = board_pose(img, K, dist)
            show(img, f"check_{k}" if visit == 1 else f"check_{k}_again")
            if Tb is None:
                print(f"pose {k}, visit {visit}: too little of the A3 sheet in view (out/check_{k}.jpg)")
            else:
                seen[k].append(Tb)
    turns, used, steady, unseen = [], [], True, []
    for k, q in enumerate(poses, 1):
        if len(seen[k]) < 2:
            unseen.append(k); continue
        Ta, Tb2 = seen[k]
        moved = np.linalg.norm(Ta[:3, 3] - Tb2[:3, 3])
        turned = np.degrees(np.arccos(np.clip((np.trace(Ta[:3, :3].T @ Tb2[:3, :3]) - 1) / 2, -1, 1)))
        if moved > REPEAT_MM or turned > REPEAT_DEG:
            steady = False
            print(f"pose {k}: did NOT repeat: the camera moved {moved:.0f} mm and {turned:.0f} deg between two visits "
                  f"(from the sheet {np.round(Ta[:3, 3], 1)}, then {np.round(Tb2[:3, 3], 1)})")
            continue
        Tm = camera_pose(q); pos = (Ta[:3, 3] + Tb2[:3, 3]) / 2
        gap = np.linalg.norm(Tm[:3, 3] - pos)
        ang = np.mean([np.degrees(np.arccos(np.clip(Tm[:3, 2] @ T[:3, 2], -1, 1))) for T in (Ta, Tb2)])
        about = [wrist_turn(q, Tm, T) for T in (Ta, Tb2)]
        turns += about; used += [(q, Ta), (q, Tb2)]
        print(f"pose {k}: camera from your chain {np.round(Tm[:3, 3], 1)}, from the sheet {np.round(pos, 1)}: "
              f"gap {gap:.1f} mm, pointing differs {ang:.1f} deg, of which {np.mean(about):+.1f} deg about the wrist axis; "
              f"repeated within {moved:.0f} mm")
    if not steady:
        print("This arm does not return to the same pose, so its corrections cannot be trusted.\n"
              "Check that the arm's joints are tight, the battery is charged and the sheet is clear, then run check again.\n"
              "If it still fails, check for joint play before using the correction.")
        return
    if unseen:
        print(f"pose {', '.join(str(k) for k in unseen)}: the sheet was not in view on both visits, so check cannot finish.\n"
              "Clear the sheet (no ball, stand or jig on it), look at the pictures in out/, and run check again.")
        return
    w = WRIST_ERROR + float(np.mean(turns))
    print(f"WRIST_ERROR is {WRIST_ERROR}: the sheet says try WRIST_ERROR = {w:.1f}")
    # where the lens sits in frame 4 by the sheet, once the wrist carries that correction
    lens = np.mean([(np.linalg.inv(base_to_frame4(dataclasses.replace(q, wrist=q.wrist + w))) @ Tb)[:3, 3]
                    for q, Tb in used], axis=0)
    apart = np.linalg.norm(lens - np.array(CAMERA_MOUNT[:3], float))
    print(f"with that, the sheet puts your lens at px {lens[0]:.0f}, py {lens[1]:.0f}, pz {lens[2]:.0f} mm in frame 4; "
          f"CAMERA_MOUNT has {CAMERA_MOUNT[0]:.0f}, {CAMERA_MOUNT[1]:.0f}, {CAMERA_MOUNT[2]:.0f} ({apart:.0f} mm apart)")


def pick(arm, cam, K, dist, z):
    """Observe the ball, solve inverse kinematics for the first waypoint, and follow the remaining waypoints."""
    ball = look(arm, cam, K, dist, z)
    plan = plan_pick(ball)
    (x, y, z), g = plan[0]
    try:
        q = dataclasses.replace(ik(x, y, z), gripper=g)
    except ValueError as e:
        raise SystemExit(f"cannot reach the point above the ball: {e}")
    s = joint_to_servo(q)
    if not within_limits(s):
        raise SystemExit("cannot reach the point above the ball: servo commands "
                         f"{np.round([s.base, s.shoulder, s.elbow, s.wrist], 1).tolist()} are outside 0 to 180")
    move_joints(arm, q); time.sleep(0.5)
    for target, g in plan[1:]:
        if g != q.gripper:                       # same place, new gripper command: open or close the jaws
            q = dataclasses.replace(q, gripper=g); go(arm, q); time.sleep(0.8)
        else:
            q = move_straight(arm, q, target)
    print("lifted: is the ball in the jaws? Check where the jaws met the ball.")
    release(arm, q)


def release(arm, q: JointAngles, seconds: float = 20.0) -> None:
    """Open the jaws when Enter is pressed, or after `seconds` by themselves: a gripper left closed on the ball
    pushes at full strength and its motor overheats."""
    if getattr(arm, "sim", True):
        return
    import threading
    pressed = threading.Event()

    def wait_for_enter():
        try:
            input()
            pressed.set()
        except EOFError:                         # no keyboard: the jaws open after the wait
            pass
    print(f"Hold a hand under the ball and press Enter to open the jaws. They open by themselves after {seconds:.0f} seconds.")
    threading.Thread(target=wait_for_enter, daemon=True).start()
    pressed.wait(seconds)
    go(arm, dataclasses.replace(q, gripper=GRIPPER_OPEN))
    print("jaws open")


class _Recorder:
    """A stand-in arm for the test: keeps every command, moves nothing."""
    sim = True

    def __init__(self):
        self.sent = []

    def move(self, s):
        self.sent.append(s)


def selftest() -> None:
    """python -m app.camera test: your functions against known answers, no camera or arm needed."""
    global CAMERA_MOUNT, WRIST_ERROR, AIM
    ok = True

    def report(name, got, want, tol=0.2):
        nonlocal ok
        good = np.allclose(np.asarray(got, float), np.asarray(want, float), atol=tol); ok &= good
        print(f"{'pass' if good else 'FAIL'}  {name}: got {np.round(np.asarray(got, float), 1).tolist()}, "
              f"expected {np.round(np.asarray(want, float), 1).tolist()}")

    mine = (CAMERA_MOUNT, WRIST_ERROR, AIM)
    CAMERA_MOUNT, WRIST_ERROR, AIM = (63.0, 35.0, -4.0, 40.0), 0.0, (0.0, 0.0, 0.0)   # the test's own numbers
    try:
        report("base_to_frame4 at the zero pose: wrist origin", base_to_frame4(JointAngles(0, 0, 0, 0, 10))[:3, 3],
               [0, 0, DH[0][2] + DH[2][0] + DH[3][0]])
        q = JointAngles(0, 20, 70, -60, 10)
        report("base_to_frame4 then the tool X(0, a4), at q = (0, 20, 70, -60): jaw tips, as your fk()",
               (base_to_frame4(q) @ X(0, A4))[:3, 3], fk(q))
        report("camera_pose at the view pose, mount (63, 35, -4, 40), WRIST_ERROR 0: camera position",
               camera_pose(joints(VIEW_Q, GRIPPER_OPEN))[:3, 3], EXPECT_CAM0)
        WRIST_ERROR = 5.0
        report("camera_pose, the same with WRIST_ERROR 5: camera position",
               camera_pose(joints(VIEW_Q, GRIPPER_OPEN))[:3, 3], EXPECT_CAM5)
        WRIST_ERROR = 0.0
        ball = np.array([10.0, 105.0, 21.0])
        report("grasp_tips((10, 105, 21))", grasp_tips(ball), [9.5, 99.5, 14])
        plan = plan_pick(ball)
        report("plan_pick((10, 105, 21)): the four jaw-tip targets", [p for p, _ in plan],
               [[9.5, 99.5, 37], [9.5, 99.5, 14], [9.5, 99.5, 14], [9.5, 99.5, 37]])
        report("plan_pick((10, 105, 21)): the four gripper commands", [g for _, g in plan],
               [GRIPPER_OPEN, GRIPPER_OPEN, GRIP_BALL, GRIP_BALL], 0)
        arm = _Recorder()
        q0 = dataclasses.replace(ik(10, 105, 37), gripper=GRIPPER_OPEN)
        q1 = move_straight(arm, q0, (10, 105, 13))
        report("move_straight from (10, 105, 37) down to (10, 105, 13): jaw tips at the end", tip(q1), [10, 105, 13], 0.5)
        print(f"info  move_straight sent {len(arm.sent)} steps to the arm (24 mm at {SPEED:.0f} mm/s, {DT} s a step)")
    finally:
        CAMERA_MOUNT, WRIST_ERROR, AIM = mine
    if CAMERA_MOUNT is not None and WRIST_ERROR is not None:
        c = camera_pose(joints(VIEW_Q, GRIPPER_OPEN))[:3, 3]
        print(f"info  with your CAMERA_MOUNT and WRIST_ERROR, the camera at the view pose is at {np.round(c, 1).tolist()}")
    print("all checks pass" if ok else "check the functions marked FAIL")


EXPECT_CAM0 = (-4.0, 130.2, 106.8)   # computed for the reference arm geometry
EXPECT_CAM5 = (-4.0, 134.2, 111.7)


MOTION_MODULES = {"forward_kinematics": "forward kinematics", "inverse_kinematics": "inverse kinematics", "jacobian_jog": "Jacobian jog"}


def unfinished(e: NotImplementedError) -> str:
    """Include the path when an unfinished function is in a motion module."""
    tb = e.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    stem = tb.tb_frame.f_code.co_filename.replace("\\", "/").rsplit("/", 1)[-1][:-3]
    return f"in {MOTION_MODULES[stem]} (app/{stem}.py): {e}" if stem in MOTION_MODULES else str(e)


def ask_height() -> float:
    """Ask which stand the ball is on; return its centre's height in Frame B (one picture gives a direction only)."""
    while True:
        t = input("Which stand is the ball on: 25 or 15 (its height in mm)? ").strip()
        if t in STANDS:
            return STANDS[t]
        print("type 25 or 15")


def main() -> None:
    ap = argparse.ArgumentParser(description="Vision-guided picking")
    ap.add_argument("mode", choices=("test", "look", "check", "pick"))
    ap.add_argument("--picture", help="look at a saved picture (out/*.jpg) instead of the camera")
    ap.add_argument("--q", help="joint angles the saved picture was taken at, e.g. 0,14.1,81.7,-64.2")
    a = ap.parse_args()
    if a.mode == "test":
        try:
            selftest()
        except NotImplementedError as e:
            print(unfinished(e))
        return
    for name, val in (("CAMERA_MOUNT", CAMERA_MOUNT), ("WRIST_ERROR", WRIST_ERROR)):
        if val is None:
            raise SystemExit(f"set {name} at the top of app/camera.py first")
    K, dist = load_lens()
    z = ask_height() if a.mode in ("look", "pick") else None
    if a.picture:
        q_view = tuple(float(v) for v in a.q.split(",")) if a.q else VIEW_Q
        look(None, None, K, dist, z, a.picture, q_view)
        return
    cam = Camera(); arm = Arm()           # the camera first: its start-up can reset the arm's board, and the servos go limp
    try:
        if a.mode == "check":
            check(arm, cam, K, dist)
        else:
            {"look": look, "pick": pick}[a.mode](arm, cam, K, dist, z)
    finally:
        cam.close(); arm.close()


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as e:
        raise SystemExit(unfinished(e))
