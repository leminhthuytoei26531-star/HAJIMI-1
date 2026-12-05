"""Move the MiniArm's jaw tips at a set velocity using the position Jacobian.

    python -m app.jacobian_jog --test   # run the offline checks
    python -m app.jacobian_jog          # open the jog window

Use ARM_SIM=1 for the jog window when testing without the physical arm.
"""
from __future__ import annotations

import sys

import numpy as np

from app.forward_kinematics import A4, DH, GRIPPER_CLOSED, fk, joint_to_servo
from scaffold.arm import LIMITS, Arm, JointAngles
from scaffold.jog_window import JogWindow, straight_line

# Link lengths in mm from the forward kinematics table.
D1 = DH[0][2]  # Frame B's origin to shoulder axis
A2 = DH[2][0]  # shoulder axis to elbow axis
A3 = DH[3][0]  # elbow axis to wrist axis

# The ready pose: elbow bent and up, gripper pointing straight down, jaw tips near (0, 100, 0)
# This avoids the singularity at the zero pose.
READY = JointAngles(0, 57.5, 67.0, -55.5, GRIPPER_CLOSED)

SPEED = 10.0     # jaw-tip speed, mm/s
DT = 0.1         # one time step, s (so one time step moves the jaw tips 1 mm)
MAX_STEP = 2.0   # largest joint change in one time step, degrees (20 degrees per second)
SIN_Q3_MIN = 0.1 # refuse a step that would bring |sin q3| below this (the boundary singularity)
R_MIN = 20.0     # refuse a step that would bring the wrist centre within this of the base axis, mm


def check_lengths() -> None:
    """Stop if D1, A2, A3 and A4 do not match the zero pose of your fk()."""
    tip = fk(JointAngles(0, 0, 0, 0, GRIPPER_CLOSED))
    expect = np.array([0.0, 0.0, D1 + A2 + A3 + A4])
    if np.max(np.abs(tip - expect)) > 0.5:
        raise SystemExit(f"fk at the zero pose gives {np.round(tip, 1)}, not {expect}: "
                         "D1, A2 or A3 was not read from your DH table correctly. Set them by hand at the top of this file.")


def jacobian(q: JointAngles) -> np.ndarray:
    """Return the 3x3 position Jacobian J_P of the wrist centre for joints 1 to 3, in mm per radian.

    Column i is the wrist-centre velocity (x, y, z) when joint i turns at 1 rad/s and the
    others stay still. With the gripper pointing straight down, the jaw tips stay a4 straight
    below the wrist centre, so they travel with its velocity and J_P is also the jaw tips' position
    Jacobian. Angles in q are in degrees.
    """
    q1, q2, q3 = np.radians([q.base, q.shoulder, q.elbow])   # 度 -> 弧度
    r = A2 * np.sin(q2) + A3 * np.sin(q2 + q3)               # 腕心到底座轴的水平距离
    h = A2 * np.cos(q2) + A3 * np.cos(q2 + q3)               # dr/dq2
    k = A3 * np.cos(q2 + q3)                                 # dr/dq3
    m = -A3 * np.sin(q2 + q3)                                # dz/dq3
    return np.array([
        [-r * np.cos(q1), -h * np.sin(q1), -k * np.sin(q1)],
        [-r * np.sin(q1),  h * np.cos(q1),  k * np.cos(q1)],
        [0.0,             -r,               m]])


def jog_step(q: JointAngles, v: np.ndarray, dt: float) -> JointAngles:
    """Return the joint angles after moving the jaw tips at velocity v (mm/s, Frame B) for dt seconds.

    Solve J_P q-dot = v for the rates of joints 1 to 3 (rad/s), add q-dot dt to q (degrees),
    and keep the gripper pointing down: q4 = q2 + q3 - 180.
    """
    qdot = np.linalg.solve(jacobian(q), v)                   # J qdot = v，解出关节速度，rad/s
    dq = np.degrees(qdot) * dt                               # 这一步每个关节转多少，度
    q1 = q.base + dq[0]
    q2 = q.shoulder + dq[1]
    q3 = q.elbow + dq[2]
    return JointAngles(q1, q2, q3, q2 + q3 - 180, q.gripper)  # 腕按 q4 = q2 + q3 - 180 跟随，夹爪保持朝下


# ---- given: you do not need to change anything below this line --------------------------

def tip(q: JointAngles) -> np.ndarray:
    return fk(q)


def det_j(q: JointAngles) -> float:
    return float(np.linalg.det(jacobian(q)))


def arm_points(q: JointAngles) -> list:
    """Base, shoulder, elbow, wrist centre and jaw tips in Frame B, for drawing the arm."""
    q1, q2, q3, q4 = np.radians([q.base, q.shoulder, q.elbow, q.wrist])
    u = np.array([-np.sin(q1), np.cos(q1)])              # the arm's direction, seen from above

    def at(r, z):
        return np.array([r * u[0], r * u[1], z])
    r_e, z_e = A2 * np.sin(q2), D1 + A2 * np.cos(q2)
    r_w, z_w = r_e + A3 * np.sin(q2 + q3), z_e + A3 * np.cos(q2 + q3)
    phi = q2 + q3 - q4                                    # the tool's angle from straight up
    return [at(0, 0), at(0, D1), at(r_e, z_e), at(r_w, z_w), at(r_w + A4 * np.sin(phi), z_w + A4 * np.cos(phi))]


def guarded_step(q: JointAngles, v: np.ndarray, dt: float):
    """jog_step with the guards. Returns (new q or None, the joint rates needed in deg/s, note or None).

    The joint rates are those J_P^-1 v needs for the set speed. If a joint would move more than
    MAX_STEP in one time step, the step is shortened in the same direction, so the jaw tips slow down
    but stay on their line, and the note says by how much.
    """
    if v[2] < 0 and tip(q)[2] + v[2] * dt < 0:
        return None, None, "refused: the jaw tips would go below z = 0"
    q_new = jog_step(q, v, dt)
    dq = np.array([q_new.base - q.base, q_new.shoulder - q.shoulder, q_new.elbow - q.elbow])
    biggest = np.max(np.abs(dq))
    scale = min(1.0, MAX_STEP / biggest) if biggest > 0 else 1.0
    note = None
    if scale < 1:   # same direction, shorter step: the jaw tips slow down but stay on the line
        q1, q2, q3 = np.array([q.base, q.shoulder, q.elbow]) + scale * dq
        q_new = JointAngles(q1, q2, q3, q2 + q3 - 180, q.gripper)
        note = f"slowed to {100 * scale:.0f}% of the set speed: a joint would move more than {MAX_STEP:.0f} deg in one time step"
    if abs(np.sin(np.radians(q_new.elbow))) < SIN_Q3_MIN:
        return None, None, f"refused: elbow nearly straight (|sin q3| < {SIN_Q3_MIN}), the boundary singularity"
    c = arm_points(q_new)[3]
    if np.hypot(c[0], c[1]) < R_MIN:
        return None, None, f"refused: wrist centre within {R_MIN:.0f} mm of the base axis"
    s = joint_to_servo(q_new)
    for name, value in s.as_dict().items():
        lo, hi = LIMITS[name]
        if not lo <= value <= hi:
            return None, None, f"refused: {name} command {value:.1f} is outside {lo} to {hi} (servo limits)"
    needed = dq / dt                                      # the joint rates J_P^-1 v asks for, deg/s
    rates = np.array([needed[0], needed[1], needed[2], needed[1] + needed[2]])
    return q_new, rates, note


def run_checks() -> None:
    """Check a straight jog in x and an outward jog in y without connecting to the arm."""
    print("Check 1: from (-40, 100, 0), jog at 10 mm/s in +x for 8 s (80 time steps), as the right arrow key does")
    path = straight_line(READY, np.array([-40.0, 100, 0]), guarded_step, tip, SPEED, DT)
    if not path or path[-1][0] is None:
        raise SystemExit(f"  could not reach (-40, 100, 0): {path[-1][2] if path else 'no step'}")
    q, tips = path[-1][0], []
    for _ in range(80):
        q, _rates, note = guarded_step(q, np.array([SPEED, 0, 0.0]), DT)
        if q is None:
            raise SystemExit(f"  stopped: {note}")
        tips.append(tip(q))
    tips = np.array(tips)
    print(f"  ended at {np.round(tips[-1], 1)}; largest distance from y = 100: {np.max(np.abs(tips[:, 1] - 100)):.2f} mm,"
          f" from z = 0: {np.max(np.abs(tips[:, 2])):.2f} mm (both should be under 1)")

    print("Check 2: jog outward in +y along the yB axis at 10 mm/s, from the ready pose")
    q, shown = READY, [100, 110, 117]
    while True:
        q_new, rates, note = guarded_step(q, np.array([0, SPEED, 0.0]), DT)
        if q_new is None:
            print(f"  stopped at y = {tip(q)[1]:.1f} mm, q3 = {q.elbow:.1f} deg: {note}")
            break
        y = tip(q_new)[1]
        while shown and y >= shown[0]:
            print(f"  y = {y:6.1f} mm: joint rates needed (deg/s) shoulder {rates[1]:6.1f}, elbow {rates[2]:6.1f}"
                  + (f"   ({note})" if note else ""))
            shown.pop(0)
        q = q_new


def main() -> None:
    check_lengths()
    if "--test" in sys.argv:
        run_checks()
        return
    arm = Arm()
    try:
        input("Hands clear of the arm, then press Enter to move to the ready pose ")
        arm.move(joint_to_servo(READY))
        JogWindow(arm, READY, guarded_step, tip, arm_points, joint_to_servo, det_j, SPEED, DT).run()
    finally:
        arm.home()
        arm.close()


if __name__ == "__main__":
    main()
