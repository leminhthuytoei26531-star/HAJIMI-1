"""MiniArm forward kinematics and conversion from joint angles to servo commands.

Set ARM_SIM=1 and run python -m app.forward_kinematics from the project root.
"""
from __future__ import annotations

import numpy as np

from scaffold.arm import Arm, JointAngles, ServoAngles

# Servo commands in degrees for each joint at the zero pose.
SERVO_OFFSET = {"base": 94, "shoulder": 89, "elbow": 86, "wrist": 84}

# Gripper command at which the jaws first touch.
GRIPPER_CLOSED = 98

# Denavit-Hartenberg table with one row per joint,
# base first: (a(i-1) in mm, alpha(i-1) in degrees, d(i) in mm, theta(i) at the zero pose in degrees)
DH = [
    (0, 0, 104, -90),  # row 1, base
    (0, 90, 0, 90),  # row 2, shoulder
    (58, 0, 0, 0),  # row 3, elbow
    (62, 180, 0, 0)   # row 4, wrist
]

# Tool length a4 in mm from wrist axis to jaw tips. The tool transform is X(0, a4).
A4 = 100


def Z(theta: float, d: float) -> np.ndarray:
    """Return the 4x4 screw displacement Z(theta, d): turn by theta about z, move d along z. theta in radians."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, -s, 0.0, 0.0],
        [s,  c, 0.0, 0.0],
        [0.0, 0.0, 1.0, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def X(alpha: float, a: float) -> np.ndarray:
    """Return the 4x4 screw displacement X(alpha, a): turn by alpha about x, move a along x. alpha in radians."""
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([
        [1.0, 0.0, 0.0, a],
        [0.0, c, -s, 0.0],
        [0.0, s,  c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])

def fk(q: JointAngles) -> np.ndarray:
    """Return the jaw-tip position (x, y, z) in Frame B, in mm.

    q holds the joint angles in degrees: 0 at the zero pose, positive the way the joint
    turns when its servo command increases.
    Multiply the four link transforms in order. Link i is
    Z(theta(i), d(i)) X(alpha(i), a(i)), with d(i) and theta(i) from row i of DH and a(i) and
    alpha(i) from row i+1; link 4 has no row 5, so it is Z alone. Then the tool transform X(0, A4).
    """
    JointAngles_rad = np.radians([q.base, q.shoulder, q.elbow, q.wrist])
    T = np.eye(4)
    for i in range(4):
        theta = JointAngles_rad[i] + np.radians(DH[i][3])  # 输入的关节角度加上DH表中的零位角度
        d = DH[i][2]  
        a = DH[i + 1][0] if i < 3 else 0  # 下一行的a(i)值，最后一行没有下一行，所以为0
        alpha = np.radians(DH[i + 1][1]) if i < 3 else 0  # 下一行的α(i)值，最后一行没有下一行，所以为0
        T_link = Z(theta, d) @ X(alpha, a)
        T = T @ T_link
    T_tool = X(0, A4)
    T_total = T @ T_tool
    tip_position = T_total[:3, 3]  # 取矩阵的前三行第四列作为末端执行器的位置
    return tip_position 

def clamp(value, lo=0, hi=180):
    """限定舵机命令转角在0-180度之内."""
    return max(lo, min(hi, value))

def joint_to_servo(q: JointAngles) -> ServoAngles:
    """Return the servo commands that put the arm at the joint angles q."""
    return ServoAngles(
        base=SERVO_OFFSET["base"] + q.base,
        shoulder=SERVO_OFFSET["shoulder"] + q.shoulder,
        elbow=SERVO_OFFSET["elbow"] + q.elbow,
        wrist=SERVO_OFFSET["wrist"] + q.wrist,
        gripper=q.gripper   # 夹爪指令本身就是舵机命令（GRIPPER_OPEN=10, GRIP_BALL=92），不加偏移
    )


# Five example poses in base, shoulder, elbow, and wrist degrees from zero.
POSES = [
    (0, 0, 0, 0),
    (0, 20, 70, -60),
    (0, 40, 60, -40),
    (45, 20, 70, -60),
    (-45, 40, 60, -40),
]


def main() -> None:
    poses = [JointAngles(*p, GRIPPER_CLOSED) for p in POSES]
    for i, q in enumerate(poses, 1):
        print(f"pose {i}: predicted tip (mm) =", np.round(fk(q), 1))
    arm = Arm()
    try:
        for i, q in enumerate(poses, 1):
            s = joint_to_servo(q)
            print(f"pose {i}: servo commands", s)
            input("Hands clear of the arm, then press Enter to move ")
            arm.move(s)
            input("Measure the jaw tips, then press Enter ")
    finally:
        # arm.home()
        arm.move(ServoAngles(
            base=SERVO_OFFSET["base"],
            shoulder=SERVO_OFFSET["shoulder"],
            elbow=SERVO_OFFSET["elbow"],
            wrist=SERVO_OFFSET["wrist"],
            gripper=0
        ))
        arm.close()


if __name__ == "__main__":
    main()
