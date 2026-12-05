"""视觉引导抓放：从多个角度扫描工作区，定位黄球，再沿规划路径放入车斗。

在项目根目录运行。离线验证时请使用 ARM_SIM=1。

    python -m app.vault_2d test                                   # 离线自检，不需要相机和机械臂
    python -m app.vault_2d plan --ball 0 100 --ball 40 110 --rim 50  # 只算路径、打印舵机指令，不连机械臂
    python -m app.vault_2d scan                                   # 机械臂转几个视角，只找球
    python -m app.vault_2d pick                                   # 扫描，只夹最远的一个，提起后等 Enter 松开
    python -m app.vault_2d pick --ball 0 100                      # 同上，但用手输的球心 x,y
    python -m app.vault_2d run --rim 50                           # 扫描 → 夹全部球 → 放进车斗
    python -m app.vault_2d run --rim 50 --window                  # 开实时画面窗口，用窗口里的按钮开始
    python -m app.vault_2d run --rim 30 --special                  # 3 个球放完后等你摆特殊物品，按 Enter 再扫一遍夹它
    python -m app.vault_2d calib                                  # 赛场标定：正前方空着，量指尖在低处偏多少，存 out/tip_error.json（约 2 到 3 分钟）

--rim 是车斗边沿到 A3 纸面的高度 (mm)，用尺子量，没有默认值。--speed 默认 1（12-03 真机测过 90°/s 到位误差不变；第一次带球先用 0.5）。
坐标都是 Frame B (mm)，角度是度。倾斜角 tilt：0 = 夹爪竖直向下，正 = 指尖朝外（离底座更远）。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass

import numpy as np

import app.camera as vision_pick
from app.forward_kinematics import A4, SERVO_OFFSET, fk, joint_to_servo
from app.inverse_kinematics import A2, A3, D1, within_limits
from scaffold.arm import LIMITS, Arm, JointAngles
from scaffold.config import OUT

# ---------------------------------------------------------------- 工作区参数
BALL_Z = vision_pick.STANDS["25"]        # 25 mm 球座上的球心在 Frame B 中的高度
DROP_XY = (90.0, 150.0)           # 车斗中心
MAT_Z = -13.0                     # 工作台纸面在 Frame B 中的高度

# ---------------------------------------------------------------- 你实测后再改的数
RADIAL_AIM = 0.0                  # 夹爪沿半径方向的修正 (mm)：夹爪总是偏外 3 mm 就填 -3。现在没测够，先 0
DROP_CLEAR = 8.0                  # 松爪时球底比车斗边沿高多少 mm

# ---------------------------------------------------------------- 选择（不是测量值）
CLEAR = vision_pick.CLEAR                # 指尖到球顶的间隙
HIGH_Z = 60.0                     # 指尖在这个高度以上才转底座：球顶 33，新 vault 边沿 37（纸面算 50 mm）
CARRY = (140.0, 90.0, 35.0)       # 收回 / 停放的姿态 (r, z, tilt)：肘舵机 140，不用旧的 168（12-03 从那里重连后，肘没到位，多折了约 35 度）
LOOK = (100.0, 140.0, 55.0)       # 看纸面的姿态。12-03 真机：旧的 (100, 120, 45) 把远处的球切在图边；这个按实测的相机下垂算，够得着的 1332 个点看到 1331 个
VIEWS = [(60.0, *LOOK), (0.0, *LOOK), (-60.0, *LOOK)]     # 扫描视角 (底座角, r, z, tilt)
# 颜色范围 (色相, 饱和度, 亮度)，12-03 真机照片量的：高处相机把球拍白（饱和度 77 起），低处有阴影时球变橙（色相 17 起）；
# vault 高处饱和度 78 起、阴影里亮度 63 起。旧范围（色相 20 起、饱和度 90 / 120 起）这两种情况都漏。
# 12-03 赛场：球座的影子落在白纸上被染黄（亮度 112–158），和球连成一块、不够圆，被漏掉；球本身亮度 227 起，所以亮度下限 110 → 170
YELLOW = ((15, 55, 170), (38, 255, 255))
BLUE = ((88, 60, 50), (115, 255, 255))
BALL_AREA, BALL_ROUND, VAULT_AREA = 600, 0.6, 2500       # 像素；圆度：圆是 1，实测球 0.76 以上，别的黄褐色块 0.5 以下
VAULT_H = 50.0                    # vault 边沿离纸面多高 (mm)。给了 --rim 就用 --rim（12-03 测试用的旧车厢是 27）
CALIB_R = (105.0, 125.0, 145.0, 160.0)   # 标定的半径 (mm)，球座上的球心离底座轴多远；中间插值
CALIB_REPEAT, CALIB_WARN = 2, 2.0        # 每个半径下去几遍；两遍差、或补偿后剩的超过这么多 mm 就提醒
CALIB_ROUNDS, CALIB_GOOD = 3, 1.0        # 最多补几轮；剩下不到这么多 mm 就不再补
CALIB_WAIT = 3.0                         # 下到位后等多久再拍，等指令和照片都稳定
ON_STAND = 0.95                   # 球的像素半径 / 按球座高度该有的半径，小于它就不在球座上（12-03：球座上 1.02–1.10，纸上 0.86）
IN_VAULT = 40.0                   # 离放球点比这近的球当作已经在车斗里 (mm)
MERGE_MM = 14.0                   # 不同视角的两个位置比这更近，就当同一个球
MAX_POSE_GAP = 30.0               # 标记算出的相机位置和关节算出的差太多 (mm)，说明机械臂没到位：停下（12-03 的实测）
DT = 0.02                         # 每步时间，s
FAST_DEG = 70.0                   # 高处转移的关节峰值速度 deg/s（再乘 --speed）；驱动上限是 100
MID_MM, MID_DEG = 60.0, 45.0      # 离开球、接近球正上方
SLOW_MM, SLOW_DEG = 25.0, 20.0    # 最后下到球、松爪前：慢
SETTLE = 0.3                      # 停下后等多久再拍（位置用照片自己的标记算，照片旧一点也不影响）
PICK_OPEN = 60.0                  # 下去夹球时夹爪只开到这里（全开 10，夹紧 92）：12-03 赛场全开把 62 mm 外的球扫倒了，60 用户看过够宽
SPECIAL = ((15, 55, 120), (72, 255, 255))   # 特殊物品的颜色：12-03 赛场的方块在相机里色相 36–63（随位置和光线变，看着偏绿），比球的范围宽；vault 的蓝从 88 起
SPECIAL_AREA = 3000               # 特殊物品至少多少像素（球约 4000，但球另外按“够圆、大小对”排除）
SPECIAL_Z = MAT_Z + 25.0 + 1.5    # 夹特殊物品时爪子中心的高度：支座顶上 1.5 mm（12-03 方片约 3 mm 厚、39 mm 宽，放在 25 mm 支座上）
SPECIAL_FLOOR = -8.0              # 夹特殊物品时指尖可以低到这里（纸面 -13）；12-03 真机夹方片用的就是它
FLOOR_Z = 2.0                     # 指尖不许低于这个高度（纸面在 -13）


class Unreachable(Exception):
    pass


class NotThere(Exception):
    """机械臂没到指令的位置（电量、卡住），继续下去会夹错地方。"""


@dataclass(frozen=True)
class Pose:
    """柱坐标：底座角 phi、指尖到底座轴的距离 r、高度 z、倾斜 tilt。"""
    phi: float
    r: float
    z: float
    tilt: float


# ---------------------------------------------------------------- 倾斜逆解
def ik_tilt(p: Pose, gripper: float) -> JointAngles:
    """指尖到 p 的关节角，肘在上。先由倾斜角从指尖退回腕心，再求解平面两连杆逆运动学。"""
    t = np.radians(p.tilt)
    wr = p.r - A4 * np.sin(t)                 # 腕心离底座轴
    wz = p.z + A4 * np.cos(t) - D1            # 腕心比肩高多少
    s = np.hypot(wr, wz)
    c3 = (s ** 2 - A2 ** 2 - A3 ** 2) / (2 * A2 * A3)
    if abs(c3) > 1:
        raise Unreachable(f"r {p.r:.0f}, z {p.z:.0f}, tilt {p.tilt:.0f}：两根连杆够不到")
    q3 = np.degrees(np.arccos(c3))
    psi = np.degrees(np.arccos(np.clip((A2 ** 2 + s ** 2 - A3 ** 2) / (2 * A2 * s), -1, 1)))
    q2 = 90 - (np.degrees(np.arctan2(wz, wr)) + psi)
    return JointAngles(p.phi, q2, q3, q2 + q3 - 180 + p.tilt, gripper)   # 给腕关节解加上倾斜角


def margin(q: JointAngles) -> float:
    """离舵机极限最近的那个关节还剩几度（负 = 超限）。"""
    s = joint_to_servo(q).as_dict()
    return min(min(s[n] - LIMITS[n][0], LIMITS[n][1] - s[n]) for n in ("base", "shoulder", "elbow", "wrist"))


def best_tilt(phi: float, points, near: float = 0.0) -> float:
    """同时够得到 points（每个是 tilt → (r, z)）的倾斜角里，离 near 最近的。先要求留 5 度，不行就 3 度。"""
    for need in (5.0, 3.0):
        good = []
        for t in np.arange(-15.0, 91.0, 1.0):
            try:
                if min(margin(ik_tilt(Pose(phi, *f(t), t), 10)) for f in points) >= need:
                    good.append(t)
            except Unreachable:
                pass
        if good:
            return float(min(good, key=lambda t: abs(t - near)))
    raise Unreachable("没有一个倾斜角能让所有舵机留 3 度余量")


def tip_for(r: float, z: float, tilt: float) -> tuple:
    """球心在 (r, z) 时指尖该在哪。把竖直抓取的几何推广到倾斜夹爪：
    沿夹爪方向多伸 (A4 - GRIP_POINT[0]) + 2，再往回退 GRIP_POINT[1]。tilt = 0 时和 grasp_tips 一样。"""
    t = np.radians(tilt)
    along = np.array([np.sin(t), -np.cos(t)])          # 夹爪方向 (r, z)
    side = np.array([np.cos(t), np.sin(t)])            # y4：竖直时朝外
    p = np.array([r, z]) + ((A4 - vision_pick.GRIP_POINT[0]) + 2.0) * along - vision_pick.GRIP_POINT[1] * side
    return float(p[0] + RADIAL_AIM), float(p[1])


def polar(x: float, y: float) -> tuple:
    return float(np.degrees(np.arctan2(-x, y))), float(np.hypot(x, y))   # 底座角与径向距离


# ---------------------------------------------------------------- 路径
def segment(a: Pose, b: Pose, gripper: float, mm_s: float, deg_s: float, floor: float = FLOOR_Z) -> list:
    """a 到 b 在 (phi, r, z, tilt) 上线性插值，返回每步关节角。任何一步超限或太低就 Unreachable。"""
    qa, qb = ik_tilt(a, gripper), ik_tilt(b, gripper)
    turn = max(abs(x - y) for x, y in zip(dataclasses.astuple(qa), dataclasses.astuple(qb)))
    dist = np.hypot(b.r - a.r, b.z - a.z)
    n = max(1, int(np.ceil(max(dist / (mm_s * DT), turn / (deg_s * DT)))))
    while True:
        out, last, biggest = [], qa, 0.0
        for k in range(1, n + 1):
            u = k / n
            p = Pose(*(x + (y - x) * u for x, y in zip(dataclasses.astuple(a), dataclasses.astuple(b))))
            q = ik_tilt(p, gripper)
            if not within_limits(joint_to_servo(q)):
                raise Unreachable(f"路上超出舵机范围：{np.round(list(joint_to_servo(q).as_dict().values()), 1).tolist()}")
            if p.z < floor:
                raise Unreachable(f"路上指尖高度 {p.z:.1f}，太低")
            biggest = max(biggest, max(abs(x - y) for x, y in zip(dataclasses.astuple(q), dataclasses.astuple(last))))
            out.append(q)
            last = q
        if biggest <= 1.2 * deg_s * DT or n > 4000:       # 指尖匀速时关节不一定匀速：有一步太快就加密
            return out
        n = int(np.ceil(n * biggest / (deg_s * DT)))


def ramp(q0: JointAngles, q1: JointAngles, peak: float) -> list:
    """关节一起从 q0 到 q1，起步和停下平滑（位置走 u²(3-2u)，最快处是平均的 1.5 倍），最快的关节峰值 peak deg/s。
    先整条检查：舵机范围；指尖不许比两端低 3 mm 以上。"""
    a, b = np.array(dataclasses.astuple(q0)), np.array(dataclasses.astuple(q1))
    n = max(1, int(np.ceil(1.5 * np.abs(b - a)[:4].max() / (peak * DT))))
    out = [JointAngles(*(a + (b - a) * u * u * (3 - 2 * u))) for u in np.arange(1, n + 1) / n]
    if not all(within_limits(joint_to_servo(q)) for q in out):
        raise Unreachable("路上超出舵机范围")
    low = min(fk(q)[2] for q in out)
    if low < min(fk(q0)[2], fk(q1)[2]) - 3.0:
        raise Unreachable(f"路上指尖会降到 {low:.0f} mm")
    return out


def swing(a: Pose, b: Pose, gripper: float, speed: float) -> list:
    """高处转移：底座和其他关节同时动。关节直线走会低，就改走指尖直线。"""
    try:
        return ramp(ik_tilt(a, gripper), ik_tilt(b, gripper), FAST_DEG * speed)
    except Unreachable:
        return segment(a, b, gripper, MID_MM * speed, MID_DEG * speed)


def joints_now(arm) -> JointAngles:
    """机械臂最后收到的指令，通过舵机偏移换回关节角。"""
    s = arm.read()
    return JointAngles(*(getattr(s, n) - SERVO_OFFSET[n] for n in ("base", "shoulder", "elbow", "wrist")), s.gripper)


def pose_of(q: JointAngles) -> Pose:
    """关节角 → (底座角, r, z, 倾斜)：ik_tilt 的 q4 = q2 + q3 - 180 + tilt 反过来。"""
    x, y, z = fk(q)
    return Pose(q.base, float(-x * np.sin(np.radians(q.base)) + y * np.cos(np.radians(q.base))), float(z),
                float(q.wrist - (q.shoulder + q.elbow - 180)))


# 待机姿态：上臂竖直、前臂和夹爪几乎竖直，肘和肩几乎不受重力力矩（省电、舵机不发热）。夹爪离纸面约 320 mm
PARK = pose_of(JointAngles(0.0, 0.0, 10.0, 0.0, vision_pick.GRIPPER_OPEN))


def route(q0: JointAngles, target: Pose, speed: float, gripper: float) -> list:
    """从现在的关节角去 target（高处的姿态）。指尖已经在 HIGH_Z 以上就直接去，不收回；太低就先竖直抬起。"""
    p, out, at = pose_of(q0), [], q0
    if p.z < HIGH_Z - 0.5:
        up = Pose(p.phi, p.r, HIGH_Z, best_tilt(p.phi, [lambda t: (p.r, HIGH_Z)], near=p.tilt))
        out = segment(p, up, q0.gripper, MID_MM * speed, MID_DEG * speed)
        at = out[-1]
    goal = dataclasses.replace(ik_tilt(target, gripper))
    try:
        return out + ramp(at, goal, FAST_DEG * speed)
    except Unreachable:                                    # 直接去会低：先收回再转（旧办法）
        back = ik_tilt(Pose(at.base, *CARRY), gripper)
        turned = ik_tilt(Pose(target.phi, *CARRY), gripper)
        deg = FAST_DEG * speed
        return out + ramp(at, back, deg) + ramp(back, turned, deg) + ramp(turned, goal, deg)


# ---------------------------------------------------------------- 标定：低处指尖的固定偏差
# 12-03 实测：下降时肩落后约 3 到 4 度，指尖偏高 8 到 13 mm、偏外几 mm；原因没查清（齿隙、螺丝或舵机没力）
TIP_ERROR_FILE = OUT / "tip_error.json"
TIP_ERROR = None                  # {"r": [...], "radial": [...], "up": [...], "speed": ...}；None = 不补


def load_tip_error(speed: float) -> None:
    """读标定表。表是某个速度量的，速度不同偏差可能不同，所以提醒。"""
    global TIP_ERROR
    TIP_ERROR = None
    if not TIP_ERROR_FILE.exists():
        print("没有标定表（out/tip_error.json）：指尖偏差不补，低处会偏高约 10 mm，先跑 calib")
        return
    TIP_ERROR = json.loads(TIP_ERROR_FILE.read_text(encoding="utf-8"))
    print(f"用 {TIP_ERROR['date']} 的标定：两遍最大差 {TIP_ERROR['spread']:.1f} mm，速度 {TIP_ERROR['speed']:g}")
    if abs(TIP_ERROR["speed"] - speed) > 0.05:
        print(f"注意：标定时速度是 {TIP_ERROR['speed']:g}，现在是 {speed:g}，偏差可能不一样")


def tip_error_at(r: float) -> tuple:
    """球心半径 r 处指尖的偏差 (偏外, 偏高)，按表插值，表外用最近的一头。"""
    if TIP_ERROR is None:
        return 0.0, 0.0
    return tuple(float(np.interp(r, TIP_ERROR["r"], TIP_ERROR[k])) for k in ("radial", "up"))


def pick_poses(ball, floor: float = FLOOR_Z) -> tuple:
    """夹一个球要经过的三个姿态 (高处, 正上方, 夹的位置) 和倾斜角。指令里已经减掉标定的偏差。"""
    phi, r = polar(ball[0], ball[1])
    er, eu = tip_error_at(r)
    top = ball[2] + vision_pick.BALL_R + CLEAR

    def grasp_at(t):
        a, b = tip_for(r, ball[2], t)
        return a - er, max(b - eu, floor + 0.5)             # 不让修正把指尖压到纸面
    t = best_tilt(phi, [grasp_at, lambda t: (grasp_at(t)[0], top)])
    rt, zt = grasp_at(t)
    return (Pose(phi, rt, HIGH_Z, best_tilt(phi, [lambda a: (rt, HIGH_Z)], near=t)),
            Pose(phi, rt, top, t), Pose(phi, rt, zt, t), t)


def pick_moves(ball, speed: float, start: Pose, op: float = PICK_OPEN, floor: float = FLOOR_Z) -> tuple:
    """夹一个球的动作表 [(关节角列表, 说明)]，从 start 出发，结束在球的斜上方（球已夹住）。
    op：下去时夹爪开多大；floor：指尖最低多低。夹特殊物品时用全开和 SPECIAL_FLOOR。"""
    cl = vision_pick.GRIP_BALL
    mid, slow = (MID_MM * speed, MID_DEG * speed), (SLOW_MM * speed, SLOW_DEG * speed)
    high, above, grasp, t = pick_poses(ball, floor)
    m = [(swing(start, high, op, speed), "到球的斜上方"),
         (segment(high, above, op, *mid), "到球正上方"),
         (segment(above, grasp, op, *slow, floor), "下到球"),
         ([dataclasses.replace(ik_tilt(grasp, op), gripper=cl)], "合爪"),
         (segment(grasp, above, cl, *mid, floor), "提起"),
         (segment(above, high, cl, *mid), "提到高处")]
    return m, high, t


def drop_moves(start: Pose, rim: float, speed: float) -> tuple:
    """从 start（夹着球）到车斗松爪。转过去时指尖高度不低于边沿上方，不从车斗侧面扫过去。"""
    op, cl = vision_pick.GRIPPER_OPEN, vision_pick.GRIP_BALL
    mid, slow = (MID_MM * speed, MID_DEG * speed), (SLOW_MM * speed, SLOW_DEG * speed)
    phi, r = polar(*DROP_XY)
    ball_z = MAT_Z + rim + DROP_CLEAR + vision_pick.BALL_R        # 松爪时球心高度
    t = best_tilt(phi, [lambda t: tip_for(r, ball_z, t)])
    rt, zt = tip_for(r, ball_z, t)
    ztravel = max(HIGH_Z, zt)
    over = Pose(phi, rt, ztravel, best_tilt(phi, [lambda a: (rt, ztravel)], near=t))
    drop = Pose(phi, rt, zt, t)
    m = []
    if start.z < ztravel:                                   # 边沿高过 HIGH_Z：先在原地抬够
        up = Pose(start.phi, start.r, ztravel, best_tilt(start.phi, [lambda a: (start.r, ztravel)], near=start.tilt))
        m.append((segment(start, up, cl, *mid), "抬到转移高度"))
        start = up
    m += [(swing(start, over, cl, speed), "到车斗上方"),
          (segment(over, drop, cl, *slow), "到松爪点"),
          ([dataclasses.replace(ik_tilt(drop, cl), gripper=op)], "松爪"),
          (segment(drop, over, op, *mid), "离开")]
    return m, over, t


def plan_all(balls, rim: float | None, speed: float, start: Pose) -> list:
    """全部动作先算好再动。远的先夹：相机挂在夹爪外侧，先清掉外圈的球，免得碰到。够不到的球跳过并说明。"""
    moves, at = [], start
    for b in sorted(balls, key=lambda b: -np.hypot(b[0], b[1])):
        try:
            m, p, t = pick_moves(b, speed, at)
            text = f"球 ({b[0]:.0f}, {b[1]:.0f}) 倾斜 {t:.0f} 度"
            if rim is not None:
                d, p, td = drop_moves(p, rim, speed)
                m, text = m + d, text + f"，放球倾斜 {td:.0f} 度"
        except Unreachable as e:
            print(f"跳过球 ({b[0]:.0f}, {b[1]:.0f})：{e}")
            continue
        print(text)
        moves += m
        at = p
    if moves:
        if rim is not None:
            moves.append((swing(at, PARK, vision_pick.GRIPPER_OPEN, speed), "收回到待机"))
        else:                                                 # 只夹不放：手要能托住球，不抬那么高
            moves.append((swing(at, Pose(at.phi, *CARRY), vision_pick.GRIP_BALL, speed), "收回"))
    return moves


def duration(moves) -> float:
    return sum(len(s) * DT + (0.8 if n in ("合爪", "松爪") else 0.0) for s, n in moves)


def play(arm, steps) -> None:
    """按 DT 一步一步发。用时刻表而不是每步睡 DT，免得发指令和存文件的时间累加。"""
    t0, sim = time.time(), getattr(arm, "sim", True)
    for k, q in enumerate(steps, 1):
        arm.move(joint_to_servo(q))
        wait = t0 + k * DT - time.time()
        if not sim and wait > 0:
            time.sleep(wait)


def execute(arm, moves) -> None:
    for steps, name in moves:
        print("  " + name)
        play(arm, steps)
        if name in ("合爪", "松爪") and not getattr(arm, "sim", True):      # 开合夹爪要等一会
            time.sleep(0.8)


# ---------------------------------------------------------------- 找球
def colour_mask(img, lo, hi):
    """只留颜色在范围里的像素，再去小噪点、补小洞。"""
    import cv2
    k = np.ones((5, 5), np.uint8)
    m = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), lo, hi)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def ball_contours(img) -> list:
    """图里像球的黄色块 [(轮廓, (u, v), 半径, 完整?)]：够大、够圆。碰到图边的不完整，圆心不可信。"""
    import cv2
    H, W = img.shape[:2]
    out = []
    for c in cv2.findContours(colour_mask(img, *YELLOW), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area, length = cv2.contourArea(c), cv2.arcLength(c, True)
        if area < BALL_AREA or 4 * np.pi * area / length ** 2 < BALL_ROUND:
            continue
        x, y, w, h = cv2.boundingRect(c)
        centre, rad = cv2.minEnclosingCircle(c)
        out.append((c, centre, rad, x > 1 and y > 1 and x + w < W - 1 and y + h < H - 1))
    return out


def find_balls(img) -> list:
    """图里所有完整的黄球 (u, v, 半径)。"""
    return [(u, v, r) for _, (u, v), r, whole in ball_contours(img) if whole]


def vault_contour(img):
    """最大的蓝色块的轮廓，没有则 None。"""
    import cv2
    cs = [c for c in cv2.findContours(colour_mask(img, *BLUE), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
          if cv2.contourArea(c) > VAULT_AREA]
    return max(cs, key=cv2.contourArea) if cs else None


def vault_outline(img, T, K, dist):
    """vault 上沿的外形，Frame B 的 (x, y) 点列，和是否完整（没碰到图边）。没看到则 None。
    碰到图边时只是它露出的部分，中心会偏。"""
    import cv2
    from scaffold.camera import ball_position, undistort
    c = vault_contour(img)
    if c is None:
        return None
    H, W = img.shape[:2]
    x, y, w, h = cv2.boundingRect(c)
    pts = [ball_position(T, *undistort(float(u), float(v), K, dist), K, MAT_Z + VAULT_H)[:2] for u, v in cv2.convexHull(c).reshape(-1, 2)]
    return np.array(pts), x > 1 and y > 1 and x + w < W - 1 and y + h < H - 1


def camera_in_B(img, K, dist, q: JointAngles):
    """相机在 Frame B 的位姿：优先用 2D 纸上的标记，看不到 6 个就用关节角（邮件的要求）。"""
    from app.markers_2d import board_pose_2d
    chain = vision_pick.camera_pose(q)
    T = board_pose_2d(img, K, dist, z=MAT_Z)
    if T is None:
        return chain, "关节角（标记不够 6 个）"
    gap = float(np.linalg.norm(T[:3, 3] - chain[:3, 3]))
    if gap > MAX_POSE_GAP:
        raise NotThere(f"标记算出的相机位置和指令差 {gap:.0f} mm：机械臂没到位，先看电量、有没有卡住")
    return T, f"标记（和关节角差 {gap:.0f} mm）"


def locate(img, K, dist, q: JointAngles) -> tuple:
    """一张图里的球在 Frame B 的位置 [(x, y, z, 离图中心多少像素)]，以及用了哪种相机位姿。"""
    from scaffold.camera import ball_position, undistort
    T, how = camera_in_B(img, K, dist, q)
    out = []
    for u, v, rad in find_balls(img):
        p = ball_position(T, *undistort(u, v, K, dist), K, BALL_Z)
        depth = float((np.linalg.inv(T) @ np.array([*p, 1.0]))[2])
        expect = K[0, 0] * vision_pick.BALL_R / depth if depth > 0 else 0.0
        if not ON_STAND * expect < rad < 1.5 * expect:     # 太小：不在球座上（掉在纸上）；太大：不是球
            print(f"  忽略：像素 ({u:.0f}, {v:.0f}) 半径 {rad:.0f}，球座上的球应该约 {expect:.0f}")
            continue
        if np.hypot(p[0] - DROP_XY[0], p[1] - DROP_XY[1]) < IN_VAULT:
            print(f"  忽略：球 ({p[0]:.0f}, {p[1]:.0f}) 在车斗里")
            continue
        out.append((float(p[0]), float(p[1]), float(p[2]), float(np.hypot(u - 320, v - 240))))
    return out, how


def merge(found) -> list:
    """同一个球在几个视角里只留离图中心最近的那次（镜头边缘误差大）。"""
    out = []
    for p in sorted(found, key=lambda p: p[3]):
        if all(np.hypot(p[0] - k[0], p[1] - k[1]) > MERGE_MM for k in out):
            out.append(p)
    return [np.array(p[:3]) for p in out]


def save_picture(img, name: str) -> None:
    """路径里有中文时 cv2.imwrite 存不了图（也不报错），所以先编码再用 Python 写文件。"""
    import cv2
    from scaffold.config import OUT
    ok, data = cv2.imencode(".jpg", cv2.rotate(img, cv2.ROTATE_180))
    if ok:
        (OUT / f"{name}.jpg").write_bytes(data.tobytes())


def open_jaws(arm) -> None:
    """先把夹爪张开：合着的夹爪会挡住相机。别的关节不动。"""
    arm.move(dataclasses.replace(arm.read(), gripper=vision_pick.GRIPPER_OPEN))
    if not getattr(arm, "sim", True):
        time.sleep(0.8)


def scan(arm, cam, K, dist, speed: float = 1.0, seen: dict | None = None) -> list:
    """转 3 个视角找球。seen 给了就把 vault 的外形存进 seen["vault"]（露得最完整的那次）。"""
    import cv2

    def area(o):
        return cv2.contourArea(o[0].astype(np.float32))
    open_jaws(arm)
    found, best = [], None
    views = VIEWS if joints_now(arm).base >= 0 else VIEWS[::-1]          # 从近的一头开始
    for k, view in enumerate(views, 1):
        play(arm, route(joints_now(arm), Pose(*view), speed, vision_pick.GRIPPER_OPEN))
        if not getattr(arm, "sim", True):
            time.sleep(SETTLE)
        q = joints_now(arm)
        for turn in range(3):                                 # 照片还是动的时候拍的，或者标记不够：再拍，最多 3 次
            img = cam.picture(skip=1)
            try:
                got, how = locate(img, K, dist, q)
                if how.startswith("标记"):
                    break
                why = NotThere("标记不够 6 个：相机没对着纸面，机械臂可能没到位")
            except NotThere as e:
                why = e
        else:
            save_picture(img, f"scan_{k}")
            raise why
        T, _ = camera_in_B(img, K, dist, q)
        save_picture(img, f"scan_{k}")
        print(f"视角 {k}（底座 {view[0]:.0f}）：相机位姿用{how}，看到 {len(got)} 个球：{[(round(g[0]), round(g[1])) for g in got]}")
        found += got
        o = vault_outline(img, T, K, dist)
        if o is not None and (best is None or (o[1], area(o)) > (best[1], area(best))):
            best = o
    balls = merge(found)
    print("球：", [tuple(np.round(b[:2], 1).tolist()) for b in balls])
    if best is not None:
        mid = np.array(cv2.minAreaRect(best[0].astype(np.float32))[0])
        print(f"vault：露出部分的中心 ({mid[0]:.0f}, {mid[1]:.0f})" + ("" if best[1] else "（没拍全，会偏向里面）"))
        if np.hypot(*(mid - DROP_XY)) > 60:
            print(f"注意：它离放球点 {DROP_XY} 很远，先看看 vault 摆对了没有")
        if seen is not None:
            seen["vault"] = best[0]
    return balls


# ---------------------------------------------------------------- 特殊物品
def find_special(img, K, dist, q: JointAngles) -> list:
    """一张图里像特殊物品的色块 [(x, y, 离图中心多少像素)]：够大、完整、不是球座上的球。位置按 SPECIAL_Z 那个高度算。"""
    import cv2
    from scaffold.camera import ball_position, undistort
    T, _ = camera_in_B(img, K, dist, q)
    balls = [(u, w) for u, w, _ in find_balls(img)]
    H, W = img.shape[:2]
    out = []
    for c in cv2.findContours(colour_mask(img, *SPECIAL), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) < SPECIAL_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue                                          # 拍不全，中心不可信
        M = cv2.moments(c)
        u, v = M["m10"] / M["m00"], M["m01"] / M["m00"]
        p = ball_position(T, *undistort(u, v, K, dist), K, SPECIAL_Z)
        if any(cv2.pointPolygonTest(c, (float(a), float(b)), False) >= 0 for a, b in balls):
            r = ball_position(T, *undistort(*min(balls, key=lambda k: np.hypot(k[0] - u, k[1] - v)), K, dist), K, BALL_Z)
            if np.hypot(r[0] - p[0], r[1] - p[1]) < 15:       # 这一块就是一个球
                continue
        if np.hypot(p[0] - DROP_XY[0], p[1] - DROP_XY[1]) < IN_VAULT:
            continue                                          # 已经在车斗里
        out.append((float(p[0]), float(p[1]), float(np.hypot(u - 320, v - 240))))
    return out


def scan_special(arm, cam, K, dist, speed: float = 1.0):
    """转 3 个视角找特殊物品，返回 (x, y, SPECIAL_Z)，没有则 None。几个视角都看到时用离图中心最近的那次。"""
    open_jaws(arm)
    found = []
    views = VIEWS if joints_now(arm).base >= 0 else VIEWS[::-1]
    for k, view in enumerate(views, 1):
        play(arm, route(joints_now(arm), Pose(*view), speed, vision_pick.GRIPPER_OPEN))
        if not getattr(arm, "sim", True):
            time.sleep(SETTLE)
        q = joints_now(arm)
        got = []
        for _ in range(3):
            img = cam.picture(skip=1)
            try:
                got = find_special(img, K, dist, q)
                break
            except NotThere:
                continue
        save_picture(img, f"special_{k}")
        print(f"视角 {k}（底座 {view[0]:.0f}）：特殊物品 {[(round(g[0]), round(g[1])) for g in got]}")
        found += got
    if not found:
        return None
    x, y, _ = min(found, key=lambda g: g[2])
    print(f"特殊物品：({x:.0f}, {y:.0f})")
    return np.array([x, y, SPECIAL_Z])


def special_moves(obj, rim: float, speed: float, start: Pose) -> list:
    """夹特殊物品（夹爪全开，指尖可以低到 SPECIAL_FLOOR），放进车斗，回待机。"""
    m, p, _ = pick_moves(obj, speed, start, op=vision_pick.GRIPPER_OPEN, floor=SPECIAL_FLOOR)
    d, p, _ = drop_moves(p, rim, speed)
    return [(st, "特殊物品：" + n) for st, n in m + d] + [(swing(p, PARK, vision_pick.GRIPPER_OPEN, speed), "收回到待机")]


# ---------------------------------------------------------------- 赛场标定
def measured_tip(T, q: JointAngles) -> np.ndarray:
    """指尖真实位置 (偏外方向 r, 侧向, 高)。T 是标记算出的相机位姿；相机到指尖的相对位置由运动学链计算，是固定的。"""
    x = (T @ np.linalg.inv(vision_pick.camera_pose(q)) @ np.r_[fk(q), 1.0])[:3]
    ph = np.radians(q.base)
    return np.array([-x[0] * np.sin(ph) + x[1] * np.cos(ph), x[0] * np.cos(ph) + x[1] * np.sin(ph), x[2]])


def calib_look(arm, cam, K, dist, ball, speed: float) -> np.ndarray:
    """按比赛夹球的同一条路下到 ball，停住量指尖真实位置，再抬起来。返回 (偏外, 侧向, 偏高)，真实减指令。"""
    from app.markers_2d import board_pose_2d
    op = vision_pick.GRIPPER_OPEN
    mid, slow = (MID_MM * speed, MID_DEG * speed), (SLOW_MM * speed, SLOW_DEG * speed)
    high, above, grasp, _ = pick_poses(ball)
    play(arm, route(joints_now(arm), high, speed, op))
    play(arm, segment(high, above, op, *mid))
    play(arm, segment(above, grasp, op, *slow))
    if not getattr(arm, "sim", True):
        time.sleep(CALIB_WAIT)
    q = joints_now(arm)
    for _ in range(3):
        T = board_pose_2d(cam.picture(skip=1), K, dist, z=MAT_Z)
        if T is not None:
            break
    play(arm, segment(grasp, above, op, *mid) + segment(above, high, op, *mid))
    if T is None:
        raise NotThere("标记不够 6 个，量不了：这一带要空着，光线够亮")
    cmd = pose_of(q)
    return measured_tip(T, q) - np.array([cmd.r, 0.0, cmd.z])


def calib(arm, cam, K, dist, speed: float) -> None:
    """正前方 (x = 0) 从 r 105 到 160 下去量指尖偏差，每个半径 CALIB_REPEAT 遍，存表；再按表补着下去一遍，看剩多少。"""
    global TIP_ERROR
    from scaffold.camera import ball_position, undistort
    TIP_ERROR = None
    open_jaws(arm)
    play(arm, route(joints_now(arm), Pose(0.0, *LOOK), speed, vision_pick.GRIPPER_OPEN))
    if not getattr(arm, "sim", True):
        time.sleep(SETTLE)
    img = cam.picture(skip=1)
    T, _ = camera_in_B(img, K, dist, joints_now(arm))
    for u, w, _ in find_balls(img):
        p = ball_position(T, *undistort(u, w, K, dist), K, BALL_Z)
        if abs(p[0]) < 40 and p[1] < 185:
            raise SystemExit(f"正前方有球 ({p[0]:.0f}, {p[1]:.0f})：先拿开，标定要空着 x = 0 一带")
    balls = [np.array([0.0, r, BALL_Z]) for r in CALIB_R]
    rows = []
    for b in balls:
        e = [calib_look(arm, cam, K, dist, b, speed) for _ in range(CALIB_REPEAT)]
        rows.append(e)
        print(f"r {b[1]:.0f}：" + "；".join(f"偏外 {x[0]:+.1f} 侧 {x[1]:+.1f} 偏高 {x[2]:+.1f}" for x in e))
    mean = np.array([np.mean(e, axis=0) for e in rows])
    spread = float(max(np.ptp([x[[0, 2]] for x in e], axis=0).max() for e in rows))
    table = {"date": time.strftime("%Y-%m-%d %H:%M"), "speed": speed, "spread": spread, "r": list(CALIB_R),
             "radial": mean[:, 0].tolist(), "up": mean[:, 2].tolist(), "side": mean[:, 1].tolist()}
    best = None
    for k in range(1, CALIB_ROUNDS + 1):                     # 补了指令会变，偏差也跟着变一点：补了再量，剩的再加进表里
        TIP_ERROR = table
        print(f"第 {k} 轮，补偿后再下去一遍：")
        left = []
        for b in balls:
            x = calib_look(arm, cam, K, dist, b, speed)
            er, eu = tip_error_at(b[1])      # 指令里减掉了 er、eu，所以“真实 - 指令”再减一次才是离想要的位置差多少
            left.append((float(x[0] - er), float(x[2] - eu)))
            print(f"r {b[1]:.0f}：还偏外 {left[-1][0]:+.1f}，还偏高 {left[-1][1]:+.1f}")
        worst = max(max(abs(a), abs(c)) for a, c in left)
        if best is None or worst < best[0]:
            best = (worst, dict(table, left=left))
        if worst <= CALIB_GOOD:
            break
        table = dict(table, radial=[a + l[0] for a, l in zip(table["radial"], left)],
                     up=[a + l[1] for a, l in zip(table["up"], left)])
    worst, TIP_ERROR = best
    TIP_ERROR_FILE.write_text(json.dumps(TIP_ERROR), encoding="utf-8")
    print(f"已存 {TIP_ERROR_FILE}：两遍最大差 {spread:.1f} mm，补偿后最大还剩 {worst:.1f} mm")
    if spread > CALIB_WARN or worst > CALIB_WARN:
        print(f"注意：超过 {CALIB_WARN:g} mm，这个表不太靠得住（查肩关节松不松、电量），正式比赛前先拿一个球试")


# ---------------------------------------------------------------- 自检
class _Recorder:
    sim = True

    def __init__(self):
        self.sent = []

    def move(self, s):
        self.sent.append(s)


def selftest() -> None:
    global TIP_ERROR
    TIP_ERROR = None
    ok = True

    def check(name, good, info=""):
        nonlocal ok
        ok &= bool(good)
        print(("pass  " if good else "FAIL  ") + name + (f"：{info}" if info else ""))

    # 1 逆解：代回正运动学
    worst = 0.0
    for p in (Pose(0, 110, 60, 20), Pose(30, 150, 60, 30), Pose(-40, 130, 40, 20), Pose(-31, 175, 60, 50)):
        want = np.array([-p.r * np.sin(np.radians(p.phi)), p.r * np.cos(np.radians(p.phi)), p.z])
        worst = max(worst, float(np.abs(fk(ik_tilt(p, 10)) - want).max()))
    check("ik_tilt 代回 fk", worst < 0.01, f"最大差 {worst:.4f} mm")
    # 2 竖直时和 grasp_tips 一致
    g = vision_pick.grasp_tips(np.array([0.0, 105.0, BALL_Z]))
    r, z = tip_for(105.0, BALL_Z, 0.0)
    check("tilt = 0 时和 grasp_tips 一致（AIM、RADIAL_AIM 都是 0 时）", np.allclose((r, z), (g[1] - vision_pick.AIM[1] + RADIAL_AIM, g[2] - vision_pick.AIM[2]), atol=0.01))
    # 3 扫描视角都在范围里
    ms = [margin(ik_tilt(Pose(*v), 10)) for v in VIEWS]
    check("扫描视角的舵机余量", min(ms) >= 5, f"最小 {min(ms):.1f} 度")
    # 4 整套动作：每条指令都在范围内，指尖不低于 FLOOR_Z
    balls = [np.array([x, y, BALL_Z]) for x, y in ((0, 100), (60, 110), (-100, 100))]
    start = PARK
    moves = plan_all(balls, 50.0, 1.0, start)
    arm = _Recorder()
    execute_quiet = [q for s, _ in moves for q in s]
    for q in execute_quiet:
        arm.move(joint_to_servo(q))
    check("三个球的整套动作都在舵机范围内", all(within_limits(s) for s in arm.sent) and len([1 for _, n in moves if n == "松爪"]) == 3, f"{len(arm.sent)} 步")
    check("指尖最低点", min(fk(q)[2] for q in execute_quiet) >= FLOOR_Z, f"{min(fk(q)[2] for q in execute_quiet):.1f} mm")
    jump = max(abs(x - y) for a, b in zip(execute_quiet, execute_quiet[1:]) if a.gripper == b.gripper
               for x, y in zip(dataclasses.astuple(a), dataclasses.astuple(b)))
    check("相邻两步最大关节跳变 < 2 度", jump < 2, f"{jump:.1f} 度")
    print(f"info  预计动作时间 {duration(moves):.0f} s（speed 1，不含扫描）")
    print("all checks pass" if ok else "有 FAIL")


# ---------------------------------------------------------------- 主程序
def typed_balls(pairs) -> list:
    return [np.array([x, y, BALL_Z]) for x, y in pairs]



# ---------------------------------------------------------------- 左侧远处坐标试夹
EDGE_STAND_FLOOR = MAT_Z + 25.0 + CLEAR


def coordinate_edge_ball(ball):
    """普通路径失效时，识别可以走左侧实拍试夹的目标。"""
    if ball is None or ball[0] >= 0 or ball[1] <= 0 or np.hypot(*ball[:2]) <= CALIB_R[-1]:
        return False
    try:
        moves, _, _ = pick_moves(ball, 1.0, PARK)
    except Unreachable:
        return True
    return any(joint_to_servo(q).shoulder > 180 for steps, _ in moves for q in steps)


def _edge_checked(steps, floor):
    limits = {"base": 179, "shoulder": 180, "elbow": 179, "wrist": 179}
    for q in steps:
        servos = joint_to_servo(q)
        s = servos.as_dict()
        if not within_limits(servos) or any(not 5 <= s[n] <= high for n, high in limits.items()):
            raise Unreachable("超出这条远处试夹路线验证用的舵机范围")
        if fk(q)[2] < floor - 0.001:
            raise Unreachable("远处试夹的指尖高度不足")
    return steps


def _edge_plan(ball, start, speed):
    phi, r = polar(*ball[:2])
    # 用球的方向和半径算入射路径。半径上限来自已实测的接近路径。
    positions = [(185, 65, 46), (185, 36, 43), (187, 29, 46), (189, 23, 51), (191, EDGE_STAND_FLOOR, 56)]
    poses = [Pose(phi, min(radius, r - 10), z, tilt) for radius, z, tilt in positions[:-1]]
    radius, z, tilt = positions[-1]
    poses.append(Pose(phi, min(radius, r - vision_pick.BALL_R / 2), z, tilt))
    speed = min(speed, .6)
    first = _edge_checked(route(start, poses[0], speed, PICK_OPEN), min(pose_of(start).z, poses[0].z) - 3)
    mid = (MID_MM * speed, MID_DEG * speed)
    paths = []
    for a, b in zip(poses, poses[1:]):
        floor = min(a.z, b.z)
        paths.append((_edge_checked(segment(a, b, PICK_OPEN, *mid), floor),
                      _edge_checked(segment(b, a, PICK_OPEN, *mid), floor)))
    carry = _edge_checked(route(first[-1], Pose(phi, *CARRY), speed, vision_pick.GRIPPER_OPEN), 62)
    return first, paths, carry


def _edge_grip_error(ball):
    x, y, z = ball
    # 远处可以用更靠近指尖的夹持位置，但夹持点仍须落在球上。
    return np.hypot(x - np.clip(x, vision_pick.GRIP_POINT[0], A4), y - vision_pick.GRIP_POINT[1]), abs(z)


def _edge_correction(current, observed_camera):
    """以当前相机实测位置为起点，算出下一小步的关节指令。"""
    ball = (vision_pick.camera_pose(current) @ np.r_[observed_camera, 1])[:3]
    phi, r = polar(*ball[:2])
    shoulder, elbow, tilt = np.meshgrid(
        np.arange(78, 91.01, .25), np.arange(8, 58.01, .5), np.arange(49, 78.01, .5), indexing="ij"
    )
    s, e, t = np.radians([shoulder, elbow, tilt + vision_pick.WRIST_ERROR])
    wr = A2 * np.sin(s) + A3 * np.sin(s + e)
    wz = D1 + A2 * np.cos(s) + A3 * np.cos(s + e)
    wrist = shoulder + elbow - 180 + tilt
    twist = np.radians(tilt)
    valid = (wz - A4 * np.cos(twist) >= EDGE_STAND_FLOOR) & (wr + A4 * np.sin(twist) <= 206)
    wrist_servo = wrist + SERVO_OFFSET["wrist"]
    valid &= (wrist_servo >= 5) & (wrist_servo <= 175)
    x = (r - wr) * np.sin(t) - (ball[2] - wz) * np.cos(t)
    y = (r - wr) * np.cos(t) + (ball[2] - wz) * np.sin(t)
    score = np.where(valid, np.hypot(x - np.clip(x, vision_pick.GRIP_POINT[0], A4 - 1),
                                   y - vision_pick.GRIP_POINT[1]), np.inf)
    i = np.unravel_index(score.argmin(), score.shape)
    if not np.isfinite(score[i]):
        return None
    target = JointAngles(phi, shoulder[i], elbow[i], wrist[i], PICK_OPEN)
    before = np.array(dataclasses.astuple(current))
    delta = np.array(dataclasses.astuple(target)) - before
    advance = np.abs(delta[:4]).max()
    if advance < .6:
        return None
    return JointAngles(*(before + delta * min(1, 4.0 / advance)))


def _edge_camera_target(before, after, point):
    transform = np.linalg.solve(vision_pick.camera_pose(after), vision_pick.camera_pose(before))
    return (transform @ np.r_[point, 1])[:3]


def _edge_observe(cam, K, dist, expected):
    from app.edge_vision import ball_in_camera

    try:
        return ball_in_camera(cam, K, dist, expected)
    except SystemExit as exc:
        print(exc)
        return None


def _edge_tip_height(q, local_ball, ball_z):
    """Estimate tip height using the observed ball and the wrist's pitch."""
    tip_from_ball = np.array([A4, 0, 0]) - local_ball
    return ball_z + float(vision_pick.base_to_frame4(q)[2, :3] @ tip_from_ball)


def _edge_try_move(arm, cam, K, dist, current, target, observed, wrist_from_camera, ball_z, moved, speed):
    """Keep a step only when the camera measures a closer approach."""
    planar, side = _edge_grip_error((wrist_from_camera @ np.r_[observed, 1])[:3])
    try:
        advance = _edge_checked(ramp(current, target, 13 * speed / .6), EDGE_STAND_FLOOR)
        retreat = _edge_checked(ramp(target, current, 13 * speed / .6), EDGE_STAND_FLOOR)
    except Unreachable:
        return None
    expected = _edge_camera_target(current, target, observed)
    expected_local = (wrist_from_camera @ np.r_[expected, 1])[:3]
    if _edge_tip_height(target, expected_local, ball_z) < EDGE_STAND_FLOOR:
        return None
    play(arm, advance)
    sample = _edge_observe(cam, K, dist, expected)
    if sample is not None:
        local = (wrist_from_camera @ np.r_[sample, 1])[:3]
        error, offset = _edge_grip_error(local)
        print(f"指尖实测：距离 {error:.1f} mm，侧偏 {offset:.1f} mm")
        if (_edge_tip_height(target, local, ball_z) >= EDGE_STAND_FLOOR
                and error < planar and error + .25 * offset < planar + .25 * side - .6):
            moved.append((advance, retreat))
            return sample
    play(arm, retreat)
    return None


def _edge_probe(arm, cam, K, dist, current, observed, wrist_from_camera, ball_z, moved, speed):
    # Some moves mainly change pitch, while others change elbow extension.
    for elbow, wrist in ((-2, -2), (2, 2), (0, -2), (0, 2), (-2, 0)):
        target = dataclasses.replace(current, elbow=current.elbow + elbow, wrist=current.wrist + wrist)
        sample = _edge_try_move(arm, cam, K, dist, current, target, observed, wrist_from_camera, ball_z, moved, speed)
        if sample is not None:
            return sample
    return None


def _edge_approach(arm, cam, K, dist, ball, paths, wrist_from_camera, moved, speed):
    from app.markers_2d import board_pose_2d

    current = joints_now(arm)
    ball_z = float(ball[2])
    try:
        pose = board_pose_2d(cam.picture(skip=1), K, dist)
    except SystemExit as exc:
        print(exc)
        return None
    if pose is None:
        pose = vision_pick.camera_pose(current)
    expected = np.linalg.solve(pose, np.r_[ball, 1])[:3]

    for advance, retreat in paths:
        observed = _edge_observe(cam, K, dist, expected)
        if observed is None:
            return None
        # Already close enough to begin using feedback, even before the last waypoint.
        local = (wrist_from_camera @ np.r_[observed, 1])[:3]
        if _edge_tip_height(current, local, ball_z) < EDGE_STAND_FLOOR:
            print("实测指尖离支架太近，退出抓取")
            return None
        if _edge_grip_error(local)[0] < vision_pick.BALL_R:
            break
        prediction = _edge_camera_target(current, advance[-1], observed)
        predicted_local = (wrist_from_camera @ np.r_[prediction, 1])[:3]
        if _edge_tip_height(advance[-1], predicted_local, ball_z) < EDGE_STAND_FLOOR:
            break
        expected = prediction
        play(arm, advance)
        moved.append((advance, retreat))
        current = joints_now(arm)

    observed = _edge_observe(cam, K, dist, expected)
    model_steps = probes = 0
    while observed is not None:
        local = (wrist_from_camera @ np.r_[observed, 1])[:3]
        if _edge_tip_height(current, local, ball_z) < EDGE_STAND_FLOOR:
            print("实测指尖离支架太近，退出抓取")
            return None
        planar, side = _edge_grip_error(local)
        print(f"远处试夹：球离夹爪末端 {planar:.1f} mm，侧偏 {side:.1f} mm")
        # Contact at the very end of the fingertips may push the ball off its stand.
        # Require a usable chord across the ball before closing.
        if moved and planar <= vision_pick.BALL_R * np.sqrt(.75) and side <= 4.5:
            print("球已进入夹持范围，合爪并试提")
            return observed
        target = _edge_correction(current, observed) if model_steps < 7 else None
        if target is not None:
            model_steps += 1
            prediction = _edge_camera_target(current, target, observed)
            error, offset = _edge_grip_error((wrist_from_camera @ np.r_[prediction, 1])[:3])
            if error + .25 * offset < planar + .25 * side - .25:
                sample = _edge_try_move(arm, cam, K, dist, current, target, observed, wrist_from_camera, ball_z, moved, speed)
                if sample is not None:
                    current = joints_now(arm)
                    observed = sample
                    continue
        if not moved or planar > vision_pick.BALL_R + 5 or probes >= 2:
            return None
        probes += 1
        observed = _edge_probe(arm, cam, K, dist, current, observed, wrist_from_camera, ball_z, moved, speed)
        current = joints_now(arm)
    return None


def _edge_with_gripper(steps, gripper):
    return [dataclasses.replace(q, gripper=gripper) for q in steps]


def _edge_take_ball(arm, cam, K, dist, ball, speed):
    from app.edge_vision import held_signature
    from scaffold.camera import camera_mount

    start = joints_now(arm)
    speed = min(speed, .6)
    first, paths, carry = _edge_plan(ball, start, speed)
    wrist_from_camera = camera_mount(*vision_pick.CAMERA_MOUNT)
    play(arm, first)
    moved = []
    detected = _edge_approach(arm, cam, K, dist, ball, paths, wrist_from_camera, moved, speed)
    if detected is not None:
        close_at = joints_now(arm)
        go = dataclasses.replace(close_at, gripper=vision_pick.GRIP_BALL)
        arm.move(joint_to_servo(go))
        time.sleep(.65)
        lower_signature = None
        lower_camera = None
        for _, retreat in reversed(moved):
            play(arm, _edge_with_gripper(retreat, vision_pick.GRIP_BALL))
            if lower_signature is None and fk(retreat[-1])[2] - fk(close_at)[2] >= 19:
                lower_signature = held_signature(cam)
                lower_camera = vision_pick.camera_pose(retreat[-1])[:3, 3]
        upper_signature = held_signature(cam)
        upper_camera = vision_pick.camera_pose(joints_now(arm))[:3, 3]
        if (lower_signature is not None and upper_signature is not None
                and np.linalg.norm(lower_camera - upper_camera) >= 15
                and np.linalg.norm(lower_signature[:2] - upper_signature[:2]) < 15
                and .75 < lower_signature[2] / upper_signature[2] < 1.33):
            play(arm, _edge_with_gripper(carry, vision_pick.GRIP_BALL))
            return joints_now(arm)

        print("合爪后未确认球已提起，退回夹取位置松爪")
        for advance, _ in moved:
            play(arm, _edge_with_gripper(advance, vision_pick.GRIP_BALL))
        arm.move(joint_to_servo(dataclasses.replace(close_at, gripper=PICK_OPEN)))

    for _, retreat in reversed(moved):
        play(arm, retreat)
    play(arm, route(joints_now(arm), PARK, speed, vision_pick.GRIPPER_OPEN))
    return None


def _coordinate_edge_pick(ball, speed):
    from scaffold import config
    from scaffold.camera import Camera, load_lens

    if config.ARM_SIM:
        _, segments, _ = _edge_plan(ball, ik_tilt(PARK, vision_pick.GRIPPER_OPEN), speed)
        print(f"远处坐标 ({ball[0]:g}, {ball[1]:g}) 通过 {len(segments)} 段接近轨迹检查，合爪需要实拍")
        return
    K, dist = load_lens()
    cam = Camera()
    try:
        input("手离开机械臂，按 Enter 连接并开始坐标试夹 ")
        arm = Arm()
        try:
            q = _edge_take_ball(arm, cam, K, dist, ball, speed)
            if q is None:
                raise SystemExit("远处坐标未确认夹起")
            print("坐标试夹成功")
            vision_pick.release(arm, q)
        finally:
            arm.close()
    finally:
        cam.close()


def main() -> None:
    global VAULT_H
    ap = argparse.ArgumentParser(description="2D 项目：扫描、夹球、放进车斗")
    ap.add_argument("mode", choices=("test", "plan", "scan", "pick", "run", "calib"))
    ap.add_argument("--ball", nargs=2, type=float, action="append", metavar=("X", "Y"), help="手输球心位置，代替扫描；几个球就写几次")
    ap.add_argument("--rim", type=float, help="车斗边沿到纸面的高度 mm（run 和 plan 要）")
    ap.add_argument("--speed", type=float, default=1.0, help="0.1 到 1")
    ap.add_argument("--special", action="store_true", help="run：3 个球放完后，等特殊物品摆好（按 Enter），再扫一遍夹它")
    ap.add_argument("--window", action="store_true", help="开实时画面窗口，用窗口里的按钮扫描 / 夹 / 全部跑（能按停）")
    a = ap.parse_args()
    if a.mode == "test":
        selftest()
        return
    if not 0.1 <= a.speed <= 1.0:
        raise SystemExit("--speed 要在 0.1 到 1 之间")
    if a.mode == "calib" and (a.ball or a.window):
        raise SystemExit("calib 不用 --ball 和 --window")
    if a.mode in ("run", "plan") and a.rim is None:
        raise SystemExit("先量车斗边沿到纸面的高度，再加 --rim")
    start = PARK
    if a.mode in ("run", "pick", "plan") and not a.window:
        load_tip_error(a.speed)
    if a.mode == "pick" and a.ball and not a.window:
        target = max(typed_balls(a.ball), key=lambda ball: np.hypot(*ball[:2]))
        if coordinate_edge_ball(target):
            try:
                _coordinate_edge_pick(target, a.speed)
            except (Unreachable, NotThere) as exc:
                raise SystemExit(str(exc)) from exc
            return
    if a.mode == "plan":
        if not a.ball:
            raise SystemExit("plan 要用 --ball 给位置")
        moves = plan_all(typed_balls(a.ball), a.rim, a.speed, start)
        for s, n in moves:
            print(f"  {n}: {len(s)} 步，终点舵机 {np.round(list(joint_to_servo(s[-1]).as_dict().values()), 1).tolist()}")
        print(f"预计 {duration(moves):.0f} s")
        return
    if a.rim is not None:
        VAULT_H = a.rim
    if a.window:
        from app.click_2d import open_window
        open_window(a.speed, a.rim)
        return
    cam = K = dist = None
    if not a.ball or a.mode == "scan":
        from scaffold.camera import Camera, load_lens
        K, dist = load_lens()
        cam = Camera()                                       # 先开相机：它启动可能让机械臂板子重启
    arm = Arm()
    try:
        input("手离开机械臂，按 Enter 开始 ")
        vision_pick.move_joints(arm, ik_tilt(start, vision_pick.GRIPPER_OPEN), seconds=4.0)
        if a.mode == "calib":
            calib(arm, cam, K, dist, a.speed)
            play(arm, route(joints_now(arm), PARK, a.speed, vision_pick.GRIPPER_OPEN))
            return
        balls = typed_balls(a.ball) if a.ball and a.mode != "scan" else scan(arm, cam, K, dist, a.speed)
        if a.mode == "scan":
            play(arm, route(joints_now(arm), PARK, a.speed, vision_pick.GRIPPER_OPEN))
            return
        start = pose_of(joints_now(arm))                      # 从现在的姿态出发，不先收回
        if not balls:
            raise SystemExit("没有找到球")
        if a.mode == "pick":
            balls = sorted(balls, key=lambda b: -np.hypot(b[0], b[1]))[:1]
        moves = plan_all(balls, a.rim if a.mode == "run" else None, a.speed, start)
        if not moves:
            raise SystemExit("没有够得到的球")
        print(f"预计动作 {duration(moves):.0f} s")
        execute(arm, moves)
        if a.mode == "run" and a.special:
            input("特殊物品摆好后按 Enter ")
            obj = scan_special(arm, cam, K, dist, a.speed)
            if obj is None:
                print("没找到特殊物品")
                play(arm, route(joints_now(arm), PARK, a.speed, vision_pick.GRIPPER_OPEN))
            else:
                execute(arm, special_moves(obj, a.rim, a.speed, pose_of(joints_now(arm))))
        if a.mode == "pick":
            vision_pick.release(arm, moves[-1][0][-1])
    except (NotThere, Unreachable) as e:
        raise SystemExit(str(e))
    finally:
        if cam is not None:
            cam.close()
        arm.close()


if __name__ == "__main__":
    main()
