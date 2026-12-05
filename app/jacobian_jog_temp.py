#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""雅可比点动仿真。用正运动学比较解析雅可比、有限差分和点动轨迹。

    python -m app.jacobian_jog_temp
    python -m app.jacobian_jog_temp --plot --no-show

检查和绘图都使用模拟数据。图片保存在 app/figures/。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Allow direct script execution and python -m app.jacobian_jog_temp.
BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.forward_kinematics import A4, DH, GRIPPER_CLOSED, JointAngles, fk  # noqa: E402

# 和 inverse_kinematics.py / jacobian_jog.py 完全相同的三行：
# DH 每一行是 (a(i-1), alpha(i-1), d(i), theta(i) at the zero pose)
D1 = DH[0][2]   # 第 1 行的 d：Frame B 原点到肩轴线
A2 = DH[2][0]   # 第 3 行的 a：肩轴线到肘轴线
A3 = DH[3][0]   # 第 4 行的 a：肘轴线到腕心
# A4 从 forward_kinematics.py 直接 import：腕心到夹爪指尖

# Windows 的 PowerShell 不一定用 UTF-8 显示；这样即使显示成问号也不会崩
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

# ---------------------------------------------------------------------------
# 1. 常量：和正式版一致，改这里就能做"如果……会怎样"的实验
# ---------------------------------------------------------------------------
READY = JointAngles(0, 57.5, 67.0, -55.5, GRIPPER_CLOSED)  # 就绪位姿

SPEED = 10.0        # 夹爪指尖速度，mm/s
DT = 0.1            # 一个时间步，s（10 mm/s 时正好每步走 1 mm）
MAX_STEP = 2.0      # 一个时间步内单个关节最多转 2°，即 20°/s
SIN_Q3_MIN = 0.1    # |sin q3| 的下限：低于它就认为肘快伸直了，拒绝再走
Z_FLOOR = 0.0       # 夹爪指尖不许低于 z = 0（Frame B 原点高度，离垫子 16 mm）


# ---------------------------------------------------------------------------
# 2. 正运动学：只算夹爪指尖，用来"看"结果
# ---------------------------------------------------------------------------
def tip(q: JointAngles) -> np.ndarray:
    """夹爪指尖在 Frame B 里的位置 (x, y, z)，mm。

    直接用正运动学计算指尖位置。
    这个函数在仿真里扮演"真实机械臂"的角色：
    我们算出关节角后，用它来判断指尖到底走到哪了。
    """
    return fk(q)


# ---------------------------------------------------------------------------
# 3. 位置雅可比 J_P —— 第 1 部分手推结果翻译成代码
# ---------------------------------------------------------------------------
def jacobian(q: JointAngles) -> np.ndarray:
    """返回腕心 O_c 的 3×3 位置雅可比 J_P，单位 mm/rad。

    行是 Frame B 的 x、y、z；列依次是基座、肩、肘。
    第 i 列的含义：别的关节不动、关节 i 以 1 rad/s 转动时，
    腕心速度 (vx, vy, vz) 是多少 mm/s —— 所以单位是 mm/rad。

    为什么只用 q1, q2, q3：
      夹爪朝下时 q4 = q2 + q3 - 180°，q4 不是自由变量；
      而且关节 4 转动时它自己的原点（腕心）根本不动，只改夹爪姿态。
      所以"位置"的雅可比是 3×3，不是 3×4。
    """
    # --- 3.1 角度换弧度 -----------------------------------------------------
    # q 里存的是度（和你 notebook、点动窗口一致）；sin/cos 只认弧度。
    q1 = np.radians(q.base)
    q2 = np.radians(q.shoulder)
    q3 = np.radians(q.elbow)

    # --- 3.2 侧平面里的四个中间量 -------------------------------------------
    # 把第 1 部分的定义照抄过来，换成一个字母，下面写矩阵才不吓人。
    c1, s1 = np.cos(q1), np.sin(q1)                 # q1 的 cos/sin，后面绕 z 转要用

    r = A2 * np.sin(q2) + A3 * np.sin(q2 + q3)      # 腕心到基座轴线的距离（mm）
    h = A2 * np.cos(q2) + A3 * np.cos(q2 + q3)      # = dr/dq2（mm/rad）
    k = A3 * np.cos(q2 + q3)                        # = dr/dq3（mm/rad）
    m = -A3 * np.sin(q2 + q3)                       # = dz_c/dq3（mm/rad）

    # 一个小巧合，省掉一个变量：dz_c/dq2 = -a2 sin q2 - a3 sin(q2+q3) = -r
    # 所以矩阵第 3 行第 2 列直接写 -r，不用再算。

    # --- 3.3 拼成矩阵 -------------------------------------------------------
    # 每一列就是把 (x, y, z) 对相应关节角求偏导的结果：
    #   第 1 列（基座）  = r * 切向方向
    #   第 2 列（肩）    = h * 径向 - r * z 方向
    #   第 3 列（肘）    = k * 径向 + m * z 方向
    # 这里的"径向"= (-sin q1, cos q1, 0)，"切向"= (-cos q1, -sin q1, 0)。
    J = np.array([
        [-r * c1, -s1 * h, -s1 * k],   # 第 1 行：vx
        [-r * s1,  c1 * h,  c1 * k],   # 第 2 行：vy
        [0.0,      -r,      m],        # 第 3 行：vz
    ], dtype=float)

    return J


# ---------------------------------------------------------------------------
# 4. 数值雅可比：专门用来验证上面的手推公式
# ---------------------------------------------------------------------------
def jacobian_numeric(q: JointAngles, step_deg: float = 1e-4) -> np.ndarray:
    """用中心差分近似 J_P，单位 mm/rad。只用来对答案，不参与仿真。

    做法：把 q1 往前后各推一点点，看指尖移动多少，除以角度的弧度增量：
        d(tip)/dq_i ≈ [tip(q + e_i) - tip(q - e_i)] / (2 * Δq)
    两个关键细节：
      1) Δq 用弧度算，否则结果差 57.3 倍（度 vs 弧度）；
      2) 推 q1/q2/q3 时，q4 必须跟着变（q4 = q2 + q3 - 180），
         否则差分里混进了"夹爪自己转动"带来的指尖速度，对不上是正常的。
    """
    base = np.array([q.base, q.shoulder, q.elbow], dtype=float)
    cols = []
    for i in range(3):                       # 对 q1、q2、q3 各做一次
        dq = np.zeros(3)
        dq[i] = step_deg                     # 只动第 i 个关节

        # 造出"往前一步"和"往后一步"两个位姿；注意 q4 跟着 q2+q3 走
        q_plus = JointAngles(*(base + dq), (base + dq)[1] + (base + dq)[2] - 180.0, q.gripper)
        q_minus = JointAngles(*(base - dq), (base - dq)[1] + (base - dq)[2] - 180.0, q.gripper)

        # 指尖位移 / 弧度增量 = 该列的近似值
        cols.append((tip(q_plus) - tip(q_minus)) / np.radians(2.0 * step_deg))

    return np.column_stack(cols)


def det_j(q: JointAngles) -> float:
    """J_P 的行列式（mm³/rad³）。手推结论：det J_P = r a2 a3 sin q3。"""
    return float(np.linalg.det(jacobian(q)))


def det_formula(q: JointAngles) -> float:
    """用第 1 部分的闭式公式算 det，和 det_j() 对照。"""
    q2 = np.radians(q.shoulder)
    q3 = np.radians(q.elbow)
    r = A2 * np.sin(q2) + A3 * np.sin(q2 + q3)
    return r * A2 * A3 * np.sin(q3)


# ---------------------------------------------------------------------------
# 5. 点动一步：把"指尖速度"翻译成"关节角变化"
# ---------------------------------------------------------------------------
def jog_step(q: JointAngles, v: np.ndarray, dt: float) -> JointAngles:
    """让夹爪指尖以速度 v（mm/s，Frame B）走 dt 秒，返回新的关节角。

    数学就一行：J_P q̇ = v  ->  q̇ = J_P⁻¹ v
    然后 q ← q + q̇·dt，最后把 q4 摆回 q2 + q3 - 180，保证夹爪一直朝下。
    """
    v = np.asarray(v, dtype=float)           # 允许传列表，统一成 numpy 数组

    # --- 5.1 求关节速率（弧度/秒）------------------------------------------
    J = jacobian(q)
    try:
        qd = np.linalg.solve(J, v)           # 比先求逆再乘更快、更稳
    except np.linalg.LinAlgError as exc:
        # det J_P = 0，臂在奇异位形：这个方向此时动不了
        raise ValueError(f"J_P 奇异（det = {np.linalg.det(J):.3g}），这个方向走不了") from exc

    # --- 5.2 弧度/秒 -> 度/步 ----------------------------------------------
    # 先乘 dt 得到这一步的弧度增量，再换成度（q 用度存）。
    dq = np.degrees(qd * dt)

    # --- 5.3 加到前三个关节上 ----------------------------------------------
    q1 = q.base + dq[0]
    q2 = q.shoulder + dq[1]
    q3 = q.elbow + dq[2]

    # --- 5.4 腕关节跟着走，夹爪保持竖直朝下 ---------------------------------
    q4 = q2 + q3 - 180.0

    # grip（夹爪开合）不变：这次点动没有让它张合
    return JointAngles(q1, q2, q3, q4, q.gripper)


# ---------------------------------------------------------------------------
# 6. 带保护的步进：会和 jacobian_jog.py 里给定的 guarded_step() 一致
# ---------------------------------------------------------------------------
def guarded_step(q: JointAngles, v: np.ndarray, dt: float):
    """jog_step + 三道保护。返回 (新的 q 或 None, 需要的关节速率 deg/s, 提示或 None)。

    三道保护（对应第 3 部分第 2 步、第 5、6 部分的现象）：
      1) 地面：z 要往下走且会穿过 z = 0 时，直接拒绝；
      2) 2° 上限：一步内任何关节要转超过 MAX_STEP，就把整步按同一比例缩短，
         指尖于是"减速"但仍沿原方向走；
      3) 肘部保护：|sin q3| 会掉到 SIN_Q3_MIN 以下（肘快伸直 = 边界奇异）时，拒绝。
    """
    v = np.asarray(v, dtype=float)

    # --- 6.1 地面检查 -------------------------------------------------------
    # 只拦"往下走"的情况；往上走不拦。
    if v[2] < 0 and tip(q)[2] + v[2] * dt < Z_FLOOR:
        return None, None, "refused: the jaw tips would go below z = 0"

    # --- 6.2 先按理想速度算一步 --------------------------------------------
    q_new = jog_step(q, v, dt)

    # 这一步实际让三个关节各转了多少度
    dq = np.array([q_new.base - q.base,
                   q_new.shoulder - q.shoulder,
                   q_new.elbow - q.elbow])

    # --- 6.3 2° 上限（限速）------------------------------------------------
    biggest = float(np.max(np.abs(dq)))      # 转得最多的那个关节
    # scale = 1 表示不用缩；否则按 2°/最大转角 的比例缩短
    scale = min(1.0, MAX_STEP / biggest) if biggest > 0 else 1.0

    note = None
    if scale < 1.0:
        # 关键：三个关节乘同一个 scale，方向不变，所以指尖还在同一条直线上，
        # 只是走得慢一点。这就是窗口状态行说"slowed to xx%"的来源。
        q1, q2, q3 = np.array([q.base, q.shoulder, q.elbow]) + scale * dq
        q_new = JointAngles(q1, q2, q3, q2 + q3 - 180.0, q.gripper)
        note = (f"slowed to {100 * scale:.0f}% of the set speed: "
                f"a joint would move more than {MAX_STEP:.0f} deg in one time step")

    # --- 6.4 肘部保护（奇异前刹车）-----------------------------------------
    if abs(np.sin(np.radians(q_new.elbow))) < SIN_Q3_MIN:
        return None, None, ("refused: elbow nearly straight "
                            f"(|sin q3| < {SIN_Q3_MIN}), the boundary singularity")

    # --- 6.5 报告"需要"的关节速率（不是缩短后的实际速率）-------------------
    # 工作表问的是"要维持这个指尖速度，关节需要多快"，所以用未缩短的 dq。
    needed = dq / dt                        # deg/s
    # 腕关节要跟着 q2+q3 走，它的速率是两者之和（窗口会显示这一列）
    rates = np.array([needed[0], needed[1], needed[2], needed[1] + needed[2]])

    return q_new, rates, note


# ---------------------------------------------------------------------------
# 7. 直线点动：等价于 scaffold/jog_window.py 的 straight_line()（Go 按钮的逻辑）
# ---------------------------------------------------------------------------
def jog_to(q: JointAngles, target, step_fn, speed: float = SPEED, dt: float = DT,
           max_steps: int = 4000):
    """让指尖从当前位置沿直线走到 target（mm），返回 (每一步的记录, 最后一个 q, 结束原因)。

    每一步都重新算"指向目标的方向"，再乘速度：
      - 离得远：v = speed * 单位方向        （正常走）
      - 只剩不到一步：v = 剩余位移 / dt      （最后一小步，别冲过头）
    记录形如 (q, rates, note)，方便后面画图。
    """
    target = np.asarray(target, dtype=float)
    history = []
    note = None

    for _ in range(max_steps):
        # 当前位置到目标的向量和距离
        d = target - tip(q)
        dist = float(np.linalg.norm(d))

        # 已经够近了（0.05 mm 以内）就停；这个容差比一步 1 mm 小得多
        if dist < 0.05:
            note = "reached the target"
            break

        # 距离够走一整步就按设定速度；不够就只走剩下的
        v = d / dt if dist < speed * dt else speed * d / dist

        q_new, rates, step_note = step_fn(q, v, dt)
        history.append((q_new, rates, step_note))   # 和 scaffold 的 straight_line 一样，记走完后的 q

        if q_new is None:                    # 被保护机制拒绝：停在这里
            note = step_note
            break

        q = q_new

    return history, q, note


# ---------------------------------------------------------------------------
# 8. 演示：把工作表第 3 部分第 4 步的两项检查跑一遍
# ---------------------------------------------------------------------------
def check_jacobian() -> None:
    """检查 1：手推的 J_P 与数值微分是否一致；det 是否等于闭式公式。"""
    print("=" * 78)
    print("检查 A：J_P 对不对（手推 vs 数值微分）")
    print("=" * 78)
    print(f"正运动学的连杆长度：d1 = {D1:g}, a2 = {A2:g}, a3 = {A3:g}, a4 = {A4:g} mm")

    # 在就绪位姿和另外两个位姿上都比一次，避免"碰巧对上"
    poses = [
        ("ready pose", READY),
        ("q = (30, 40, 80)", JointAngles(30, 40, 80, 40 + 80 - 180, GRIPPER_CLOSED)),
        ("q = (-25, 70, 50)", JointAngles(-25, 70, 50, 70 + 50 - 180, GRIPPER_CLOSED)),
    ]

    for name, q in poses:
        J = jacobian(q)                      # 手推公式
        Jn = jacobian_numeric(q)             # 数值微分
        err = float(np.max(np.abs(J - Jn)))  # 逐个元素比，取最大的差
        print(f"\n{name}: 最大差值 = {err:.2e} mm/rad")
        # 1e-6 已经很宽松：数值微分本身有舍入误差，1e-8 量级是正常的
        assert err < 1e-6, f"{name}: 手推的 J_P 与数值微分差 {err:.3g}，公式或符号有错"

    # --- 就绪位姿的矩阵和 det ----------------------------------------------
    J = jacobian(READY)
    print("\n就绪位姿的 J_P（行 = x, y, z；列 = 基座 / 肩 / 肘），单位 mm/rad：")
    print(f"{'':>5}{'基座':>12}{'肩':>12}{'肘':>12}")
    for row_name, row in zip("xyz", J):
        print(f"{row_name:>5}{row[0]:12.2f}{row[1]:12.2f}{row[2]:12.2f}")

    # 列的模长可以当场自检：第 1 列 = r，第 3 列 = a3，第 2 列 = 肩到腕心的距离
    norms = np.linalg.norm(J, axis=0)
    print(f"\n三列的模长 = {np.round(norms, 2)} mm")
    print(f"  第 1 列应等于 r，第 3 列应等于 a3 = {A3:g}，第 2 列应等于肩到腕心的距离")

    det_val = det_j(READY)
    det_ref = det_formula(READY)
    print(f"\ndet J_P        = {det_val:.1f} mm^3/rad^3")
    print(f"r a2 a3 sin q3 = {det_ref:.1f} mm^3/rad^3")
    assert abs(det_val - det_ref) < 1e-6 * abs(det_ref), "det 与闭式公式不一致"

    # 行列式不为零 = 不是奇异位形，可以放心求逆
    assert abs(det_val) > 1.0, "就绪位姿不该是奇异位形"
    print("\n[ok] J_P 与数值微分一致，且 det J_P = r a2 a3 sin q3")


def check_x_jog() -> dict:
    """检查 2：从 (-40, 100, 0) 沿 +x 走 80 步（8 s，80 mm），看路径有多直。

    对应工作表第 3 部分第 4 步，也是按方向键 Right 的效果。
    """
    print("\n" + "=" * 78)
    print("检查 B：x 方向点动（从 (-40, 100, 0) 出发，10 mm/s，80 步）")
    print("=" * 78)

    start = np.array([-40.0, 100.0, 0.0])

    # 8.1 先走到起点（就绪位姿的指尖并不在 (-40,100,0)）
    _, q, note = jog_to(READY, start, guarded_step)
    if note != "reached the target":
        raise SystemExit(f"走不到起点 {start}：{note}")

    # 8.2 然后固定速度 v = (+10, 0, 0) mm/s，连走 80 步
    tips = [tip(q)]                          # 记录每一步之后的指尖位置
    q_after = q
    for _ in range(80):
        q_new, _rates, step_note = guarded_step(q_after, np.array([SPEED, 0.0, 0.0]), DT)
        if q_new is None:                    # 理论上不该发生（x 方向离奇异很远）
            raise SystemExit(f"  x 点动被拒绝：{step_note}")
        q_after = q_new
        tips.append(tip(q_after))
    tips = np.array(tips)

    # 8.3 报告：终点，以及偏离 y = 100、z = 0 的最大量
    end = tips[-1]
    dev_y = float(np.max(np.abs(tips[:, 1] - 100.0)))
    dev_z = float(np.max(np.abs(tips[:, 2] - 0.0)))
    print(f"起点 = {np.round(tips[0], 2)}")
    print(f"终点 = {np.round(end, 2)}        （期望 x ≈ 40）")
    print(f"偏离 y = 100 的最大值 = {dev_y:.3f} mm")
    print(f"偏离 z = 0   的最大值 = {dev_z:.3f} mm")
    print("  两项都应小于 1 mm —— 这就是用 J_P 走直线的意义。")

    # 8.4 断言：不许跑偏太多，否则说明 jog_step 写错了
    assert abs(end[0] - 40.0) < 1.0, f"x 终点偏差太大：{end[0]:.2f}"
    assert dev_y < 1.0 and dev_z < 1.0, "路径不够直"

    return {"tips": tips, "q": q_after}


def check_outward_jog() -> dict:
    """检查 3：沿 +y 往外走，直到保护机制拒绝。记录关节速率怎么涨、停在哪里。

    对应工作表第 3 部分第 4 步的第二项、第 5 部分和第 6 部分。
    """
    print("\n" + "=" * 78)
    print("检查 C：向外点动（沿 +y，直到被拒绝）")
    print("=" * 78)

    q = READY
    tips, rates_hist, q3_hist = [tip(q)], [], [q.elbow]
    slowed_at = None
    milestones = [110.0, 117.0]              # 工作表要求记录的 y
    stopped_reason = None

    for _ in range(2000):                    # 最多 200 s，肯定够
        q_new, rates, note = guarded_step(q, np.array([0.0, SPEED, 0.0]), DT)

        # 第一次出现 "slowed" 的提示，就是开始减速的位置
        if note and "slowed" in note and slowed_at is None:
            slowed_at = float(tip(q)[1])
            print(f"  y = {slowed_at:6.2f} mm 起开始减速（2° 上限生效）")

        if q_new is None:
            stopped_reason = note
            print(f"\n  停在 y = {tip(q)[1]:.2f} mm, q3 = {q.elbow:.2f}°")
            print(f"  原因：{note}")
            break

        # 走到里程碑附近时，打印"维持 10 mm/s 需要多快的关节"
        y_new = float(tip(q_new)[1])
        while milestones and y_new >= milestones[0]:
            print(f"  y = {y_new:6.2f} mm: 需要的关节速率 肩 {rates[1]:6.1f} °/s，"
                  f"肘 {rates[2]:6.1f} °/s")
            milestones.pop(0)

        q = q_new
        tips.append(tip(q))
        rates_hist.append(rates)
        q3_hist.append(q.elbow)

    if stopped_reason is None:
        raise SystemExit("  2000 步还没停：保护机制没生效")

    # 断言：必须是“肘部保护”让它停的，而且 |sin q3| 确实接近 0.1
    assert "elbow nearly straight" in stopped_reason, "停止原因应该是肘部保护"
    assert abs(np.sin(np.radians(q.elbow))) < 0.2, "停下时肘应该已经很直"

    return {"tips": np.array(tips), "rates": np.array(rates_hist),
            "q3": np.array(q3_hist), "q": q}


# ---------------------------------------------------------------------------
# 9. 可选：把结果画出来（只有 --plot 时才用 matplotlib）
# ---------------------------------------------------------------------------
def plot_results(x_data: dict, y_data: dict, out_dir: Path, show: bool) -> None:
    """三张图：x 点动的俯视路径、z 的漂移、外推时的关节速率。"""
    import matplotlib
    if not show:                                  # 无界面模式：不弹窗，只存文件
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # (a) 俯视图：x 方向点动的轨迹，看它是不是一条直线
    tips = x_data["tips"]
    ax = axes[0]
    ax.plot(tips[:, 0], tips[:, 1], "-", color="tab:red", lw=1.6, label="jaw tips")
    ax.plot([-40, 40], [100, 100], "--", color="0.5", lw=1, label="the line to follow")
    ax.set_xlabel("xB (mm)")
    ax.set_ylabel("yB (mm)")
    ax.set_title("(a) x jog, top view")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (b) z 的漂移：应该一直贴着 0
    ax = axes[1]
    steps = np.arange(len(tips))
    ax.plot(steps, tips[:, 2], "-", color="tab:blue")
    ax.axhline(0, ls="--", color="0.5", lw=1)
    ax.set_xlabel("time step")
    ax.set_ylabel("tip z (mm)")
    ax.set_title("(b) x jog, height")
    ax.grid(alpha=0.3)

    # (c) 外推：左轴 = 肘的速率；右轴 = |sin q3|（掉到 0.1 就被拒绝）
    ytips = y_data["tips"]
    rates = y_data["rates"]
    q3 = y_data["q3"]
    ax = axes[2]
    ax.plot(ytips[1:, 1], rates[:, 2], "-", color="tab:blue", label="elbow rate")
    ax.axhline(MAX_STEP / DT, ls=":", color="tab:blue", lw=1, alpha=0.7)
    ax.set_xlabel("tip y (mm)")
    ax.set_ylabel("elbow rate (deg/s)", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(alpha=0.3)
    ax.set_title("(c) outward jog: rates blow up")

    ax2 = ax.twinx()                     # 右边再挂一个纵轴
    ax2.plot(ytips[1:, 1], np.abs(np.sin(np.radians(q3[1:]))), "-", color="tab:red")
    ax2.axhline(SIN_Q3_MIN, ls=":", color="tab:red", lw=1, alpha=0.7)
    ax2.set_ylabel("|sin q3|", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    fig.suptitle("Jacobian jog simulation", y=1.02)
    fig.tight_layout()
    png = out_dir / "jacobian_jog_simulation.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    print(f"\n图已保存：{png}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. 入口：命令行参数
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="雅可比点动仿真")
    parser.add_argument("--plot", action="store_true", help="把结果画成图并保存到 figures/")
    parser.add_argument("--no-show", action="store_true", help="只存图，不弹窗（无界面环境用）")
    parser.add_argument("--no-checks", action="store_true", help="跳过两项点动检查，只跑 J_P 自检")
    args = parser.parse_args()

    # 先做最基本的长度自检：零位姿时指尖应该在 (0, 0, d1+a2+a3+a4)
    zero = tip(JointAngles(0, 0, 0, 0, GRIPPER_CLOSED))
    expect = np.array([0.0, 0.0, D1 + A2 + A3 + A4])
    assert np.max(np.abs(zero - expect)) < 0.5, (
        f"零位姿指尖 {np.round(zero, 1)} != {expect}：D1/A2/A3 读错了")

    # A. 雅可比本体
    check_jacobian()

    x_data = y_data = None
    if not args.no_checks:
        # B. x 方向直线点动
        x_data = check_x_jog()
        # C. 向外点动直到奇异
        y_data = check_outward_jog()

    # D. 可选画图
    if args.plot and x_data and y_data:
        plot_results(x_data, y_data, BASE / "figures", show=not args.no_show)

    # 汇总关节速率和奇异点限制。
    print("\n" + "=" * 78)
    print("仿真结论")
    print("=" * 78)
    print(f"  det J_P(ready) = {det_j(READY):.1f} mm^3/rad^3")
    print("  关节速率 ∝ 1/det J_P ∝ 1/sin q3：臂越直，同样的指尖速度需要越大的关节速率。")
    print(f"  |sin q3| < {SIN_Q3_MIN} 时拒绝、单步 > {MAX_STEP:.0f}° 时限速 —— "
          "这就是臂到不了完全伸展的原因。")


if __name__ == "__main__":
    main()
