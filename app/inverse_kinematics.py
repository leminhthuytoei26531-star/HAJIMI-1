"""Convert a desired jaw-tip position to the MiniArm's joint angles.

Run python -m app.inverse_kinematics to follow the example positions in
simulator mode. Use --boundary for reach limits.
"""
from __future__ import annotations

import sys

import numpy as np

from app.forward_kinematics import A4, DH, GRIPPER_CLOSED, fk, joint_to_servo
from scaffold.arm import LIMITS, Arm, JointAngles, ServoAngles

# Link lengths in mm come from the forward kinematics table. Each DH row is
# (a(i-1), alpha(i-1), d(i), theta(i)).
D1 = DH[0][2]  # Frame B's origin (underside of the base box) to shoulder axis: d1 in row 1
A2 = DH[2][0]  # shoulder axis to elbow axis: a2 in row 3
A3 = DH[3][0]  # elbow axis to wrist axis: a3 in row 4
# A4, wrist axis to jaw tips, comes from forward_kinematics.py.


def check_lengths() -> None:
    """Stop if D1, A2, A3 and A4 do not match the zero pose of your fk(): the jaw tips straight up at D1 + A2 + A3 + A4."""
    tip = fk(JointAngles(0, 0, 0, 0, GRIPPER_CLOSED))
    expect = np.array([0.0, 0.0, D1 + A2 + A3 + A4])
    if np.max(np.abs(tip - expect)) > 0.5:
        raise SystemExit(f"fk at the zero pose gives {np.round(tip, 1)}, not {expect}: "
                         "D1, A2 or A3 was not read from your DH table correctly. Set them by hand at the top of this file.")
    # Frame B's origin is the underside of the base box, 16 mm above the mat (the base stands on feet),
    # so d1 is about 104. A d1 measured from the table (about 120) would put every z = 0 task pose on the mat.
    if D1 > 112:
        raise SystemExit(f"D1 is {D1}: d1 runs from the underside of the base box, 16 mm above the mat, not from the table. "
                         "Subtract 16 from d1 in your DH table (forward_kinematics.py and your notebook), then run again.")


def ik(x: float, y: float, z: float) -> JointAngles:
    """Return the joint angles that put the jaw tips at (x, y, z), in mm in Frame B.
    The gripper points straight down and the elbow is up. Angles are in
    degrees from the zero pose; the gripper is GRIPPER_CLOSED.
    Raise ValueError("out of reach") if cos q3 is outside -1 to 1."""

    r = np.sqrt(x**2 + y**2)
    dz = z + A4 - D1
    s = np.sqrt(r**2 + dz**2)
    c3 = (s**2 - A2**2 - A3**2) / (2 * A2 * A3)
    if c3 < -1 or c3 > 1:
        raise ValueError("out of reach")
    q3 = np.degrees(np.arccos(c3))
    psi = np.degrees(np.arccos((A2**2 + s**2 - A3**2) / (2 * A2 * s)))
    phi = np.degrees(np.arctan2(dz, r))
    q2 = 90 - (phi + psi)
    q4 = q2 + q3 - 180
    q1 = np.degrees(np.arctan2(-x, y))
    return JointAngles(base=q1, shoulder=q2, elbow=q3, wrist=q4, gripper=GRIPPER_CLOSED)


def within_limits(s: ServoAngles) -> bool:
    """Return True if every servo command in s is inside its servo limits in LIMITS."""
    return all(lo <= getattr(s, name) <= hi for name, (lo, hi) in LIMITS.items())


# Five jaw-tip target positions in Frame B, in mm.
# z = 0 is the height of Frame B's origin, so the jaw tips stop 16 mm above the mat.
TASK_POSES = [
    (0, 100, 0),    # T1
    (0, 108, 0),    # T2
    (-70, 70, 0),   # T3
    (72, 72, 0),    # T4
    (60, 90, 0),    # T5
]

# Three reach checks on the yB axis at z = 0. Use the inner and
# outer edge from your notebook: each entry is (0, y, 0).
BOUNDARY = [
    None,  # B1: inner edge - 5 mm (outside the workspace)
    None,  # B2: outer edge - 5 mm (inside)
    None,  # B3: outer edge + 5 mm (outside the workspace)
]


def plan(pose) -> ServoAngles | None:
    """Solve one task pose and print the working. Return its servo commands, or None if it cannot be reached."""
    try:
        q = ik(*pose)
    except ValueError:
        print("  out of reach: nothing will be sent")
        return None
    print("  q (degrees) =", np.round([q.base, q.shoulder, q.elbow, q.wrist], 1))
    print("  check, fk(q) =", np.round(fk(q), 1))
    s = joint_to_servo(q)
    print("  servo commands =", np.round([s.base, s.shoulder, s.elbow, s.wrist], 1))
    if not within_limits(s):
        print("  outside the servo limits: nothing will be sent")
        return None
    return s


def main() -> None:
    check_lengths()
    boundary = "--boundary" in sys.argv
    poses = BOUNDARY if boundary else TASK_POSES
    if None in poses:
        raise SystemExit("Provide the three target points in BOUNDARY first.")
    # Names follow the list: T1, T2, ... or B1, B2, ..., however many entries it has.
    names = [f"{'B' if boundary else 'T'}{i}" for i in range(1, len(poses) + 1)]
    plans = []
    for name, t in zip(names, poses):
        print(f"{name}: task pose {t}")
        plans.append(plan(t))
    arm = Arm()
    try:
        for name, t, s in zip(names, poses, plans):
            if s is None:
                print(f"{name}: skipped")
                continue
            input(f"{name}: hands clear of the arm, then press Enter to move ")
            arm.move(s)  # to the task pose, gripper pointing down
            input(f"{name}: measure the jaw tips, take the ruler away, then press Enter ")
            # The arm goes straight on to the next task pose. On the way the jaws dip at most 6 mm
            # below z = 0 (T1 to T2), still about 10 mm above the mat.
    finally:
        arm.home()
        arm.close()


if __name__ == "__main__":
    main()
