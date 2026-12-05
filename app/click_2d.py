"""实时画面窗口：标出球和蓝色 vault 的轮廓；点哪去哪；也能扫描、夹球、整套跑。

    python -m app.click_2d                          # 真机（.env 的 ARM_SIM=0）：看画面、点哪去哪、扫描、夹一个
    python -m app.click_2d --rim 27                 # 量好车斗边沿到纸面的高度，才有“全部跑”
    python -m app.click_2d --demo examples/captures/scan_2.jpg    # 不连相机和机械臂，用一张存好的照片试窗口

两种高度（窗口里选）：
    球 + 球座   点球的中心。按球心高度 22.1 算位置，指尖停在球顶上方 HOVER
    vault       点 vault 的上沿。按 --rim 的高度算位置（没给就按 50 mm），指尖停在上沿上方 HOVER
按键：空格 / Esc 停；左右方向键转底座 20 度；V 回观察姿态；P 待机（竖直，省电）；O 松爪。
启动和扫描前都会先张开夹爪，免得挡住相机。

画面约 2 秒一张（640x480 走 USB 串口就这么快）。点击的位置是用那一张照片自己的标记算的，所以画面晚一点也不影响。
"""
from __future__ import annotations

import argparse
import dataclasses
import threading
import time

import numpy as np

import app.camera as vision_pick
from app import vault_2d as v
from app.forward_kinematics import joint_to_servo
from app.markers_2d import board_pose_2d
from scaffold.arm import Arm, JointAngles

HOVER = 10.0                      # 指尖停在球顶 / vault 上沿上方多少 mm
GAP_STOP = 30.0                   # 停稳后，标记算出的相机位置和指令算的差超过这个，就认为机械臂没到位
SETTLE_S = 4.0                    # 停下多久以后的照片才算“停稳”（照片到电脑前有 2 秒左右延迟）
TURN_DEG = 20.0
HOLD_S = 20.0                     # “夹一个”提起后，最多抓住多久就自己松开（夹爪电机会发热）

# 名称: (算位置用的高度, 指尖停的高度)，Frame B
def modes() -> dict:
    return {"球 + 球座": (v.BALL_Z, v.BALL_Z + vision_pick.BALL_R + HOVER),
            f"vault {v.VAULT_H:.0f} mm": (v.MAT_Z + v.VAULT_H, v.MAT_Z + v.VAULT_H + HOVER)}


# ---------------------------------------------------------------- 计算（不碰硬件，可以离线测）
joints_now = v.joints_now


def moves_to(q0: JointAngles, x: float, y: float, z: float, speed: float) -> list:
    """从现在的关节角到 (x, y) 上方、指尖高 z：指尖够高就直接转过去（太低先竖直抬起），到高处再竖直下去。"""
    g = vision_pick.GRIPPER_OPEN
    phi, r = v.polar(x, y)
    t = v.best_tilt(phi, [lambda a: (r, z)])
    high = v.Pose(phi, r, v.HIGH_Z, v.best_tilt(phi, [lambda a: (r, v.HIGH_Z)], near=t))
    target = v.Pose(phi, r, z, t)
    return (v.route(q0, high, speed, g)
            + v.segment(high, target, g, v.SLOW_MM * speed, v.SLOW_DEG * speed))


def click_point(T, K, dist, xd: float, yd: float, z: float):
    """窗口里的像素 (xd, yd) → Frame B 里高度 z 的点。窗口的图转了 180 度，所以先转回去。"""
    from scaffold.camera import ball_position, undistort
    u, w = undistort(639 - xd, 479 - yd, K, dist)
    d = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (w - K[1, 2]) / K[1, 1], 1.0])
    if d[2] > -0.15:
        raise v.Unreachable("这一点的视线太平（快看到远处了），点近一点的地方")
    return ball_position(T, u, w, K, z)


def project(T, K, dist, p):
    """Frame B 的点在窗口里的像素；在相机背后返回 None。"""
    import cv2
    M = np.linalg.inv(T)
    if (M @ np.r_[p, 1.0])[2] < 5:
        return None
    rv, _ = cv2.Rodrigues(M[:3, :3])
    q, _ = cv2.projectPoints(np.array([p], float), rv, M[:3, 3], K, dist)
    u, w = q.ravel()
    return 639 - u, 479 - w


# ---------------------------------------------------------------- 图像：标出球和 vault
def outlines(im) -> tuple:
    """im 里的球 [(轮廓, 圆心, 半径, 完整?)] 和蓝色 vault 的轮廓（没有则 None）。扫描和窗口用同一套识别（vault_2d）。"""
    return v.ball_contours(im), v.vault_contour(im)


def annotate(im, f, K, dist, vault_known=None) -> None:
    """把轮廓画到窗口的图 im 上（已转正）。球旁边写它在 Frame B 的 (x, y)。
    vault_known：扫描时记住的 vault 外形（Frame B），在阴影里、拍不全时也照样画（橙色）。"""
    import cv2
    balls, vault = outlines(im)
    for c, (cx, cy), r, whole in balls:
        cv2.drawContours(im, [c], -1, (0, 0, 255), 2)
        cv2.circle(im, (int(cx), int(cy)), 3, (0, 0, 255), -1)
        label = "ball (cut off)"
        if whole:
            label = "ball"
            if f.T is not None:
                try:
                    p = click_point(f.T, K, dist, cx, cy, v.BALL_Z)
                    label = f"ball ({p[0]:.0f}, {p[1]:.0f})"
                except v.Unreachable:
                    pass
        cv2.putText(im, label, (int(cx - 45), max(14, int(cy - r - 6))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    if vault is not None:
        cv2.drawContours(im, [vault], -1, (0, 255, 0), 2)                  # 实际边界
        hull = cv2.convexHull(vault)
        box = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
        cv2.polylines(im, [box], True, (255, 255, 0), 1)                     # 拉直的多边形
        x, y, w, h = cv2.boundingRect(vault)
        cv2.putText(im, "vault", (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2, cv2.LINE_AA)
    if vault_known is not None and f.T is not None:
        px = [project(f.T, K, dist, np.array([a, b, v.MAT_Z + v.VAULT_H])) for a, b in vault_known]
        if all(p is not None for p in px):
            cv2.polylines(im, [np.array(px, np.float32).round().astype(np.int32)], True, (0, 140, 255), 2)


# ---------------------------------------------------------------- 后台：机械臂和相机各一个线程
class Frame:
    def __init__(self, img, T, how, gap):
        self.img, self.T, self.how, self.gap = img, T, how, gap


class Stopped(Exception):
    pass


class Guard:
    """包住机械臂：每一条指令前看一下有没有按停。vault_2d 的整套动作直接用它。"""

    def __init__(self, arm, worker):
        self.arm, self.worker, self.sim = arm, worker, getattr(arm, "sim", True)

    def read(self):
        return self.arm.read()

    def move(self, s):
        if self.worker.stop.is_set():
            raise Stopped
        self.arm.move(s)


class Feed:
    """包住相机线程的画面，接口同 Camera.picture()：等 skip + 1 张新画面（机械臂停稳后的）。"""

    def __init__(self, worker):
        self.worker = worker

    def picture(self, skip: int = 2):
        w, want, t0 = self.worker, self.worker.count + skip + 1, time.time()
        while w.count < want:
            if w.stop.is_set():
                raise Stopped
            if time.time() - t0 > 15:
                raise SystemExit("等不到相机画面：拔插一下相机线")
            time.sleep(0.05)
        return w.frame.img


class Worker:
    """机械臂只在这个线程里动；相机只在自己的线程里读。窗口只读结果。"""

    def __init__(self, arm, cam, K, dist, speed, picture=None):
        self.arm, self.cam, self.K, self.dist, self.speed, self.picture = arm, cam, K, dist, speed, picture
        self.frame, self.count, self.message = None, 0, "等第一张画面（开相机要几秒）"
        self.balls, self.vault, self.drop = [], None, threading.Event()
        self.todo, self.lock = None, threading.Lock()
        self.stop, self.quit = threading.Event(), threading.Event()
        self.busy, self.idle_since, self.cam_error = False, time.time(), ""
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self.run_arm, self.run_cam)]

    def start(self):
        for t in self.threads:
            t.start()

    def close(self):
        self.stop.set(); self.quit.set()
        for t in self.threads:
            t.join(timeout=8)

    # 机械臂
    def ask(self, name, make):
        """make() 返回关节角列表。正在动的时候不接新的。"""
        with self.lock:
            if self.busy or self.todo:
                self.message = "还在动，先等它停（空格 = 停）"
                return
            self.stop.clear()
            self.todo = (name, make)

    def run_arm(self):
        while not self.quit.is_set():
            with self.lock:
                job, self.todo = self.todo, None
                self.busy = job is not None
            if job is None:
                time.sleep(0.05)
                continue
            name, make = job
            try:
                steps = make()
                if steps is None:                     # 整套动作（扫描 / 夹 / 全部跑）自己走完了
                    continue
                self.message = f"{name}：{len(steps)} 步，约 {len(steps) * v.DT:.0f} s"
                done = True
                try:
                    v.play(Guard(self.arm, self), steps)
                except Stopped:
                    done = False
                self.message = f"{name}：到了" if done else f"{name}：已停"
            except v.Unreachable as e:
                self.message = f"够不到：{e}"
            except Stopped:
                self.message = f"{name}：已停"
            except (v.NotThere, SystemExit) as e:
                self.message = f"停下：{e}"
            except Exception as e:
                self.message = f"出错，停下：{e}"
            finally:
                self.idle_since = time.time()
                with self.lock:
                    self.busy = False

    # 相机
    def run_cam(self):
        while not self.quit.is_set():
            img = self.picture.copy() if self.picture is not None else self.cam._next(wait=4.0)
            if self.picture is not None:
                time.sleep(1.0)
            if img is None or img.shape[:2] != (480, 640):
                self.cam_error = "相机没有画面：拔插一下相机线"
                continue
            self.cam_error = ""
            self.frame = self.analyse(img)
            self.count += 1
            if self.count == 1:
                self.message = "就绪"

    def analyse(self, img) -> Frame:
        # --demo 的照片不会变，不拿它判断机械臂有没有到位
        settled = self.picture is None and not self.busy and time.time() - self.idle_since > SETTLE_S
        chain = vision_pick.camera_pose(joints_now(self.arm))
        T = board_pose_2d(img, self.K, self.dist, z=v.MAT_Z)
        if T is not None:
            gap = float(np.linalg.norm(T[:3, 3] - chain[:3, 3])) if settled else None
            return Frame(img, T, "标记", gap)
        return Frame(img, chain if settled else None, "关节角（标记不够 6 个）" if settled else "没有位置（标记不够，机械臂还在动）", None)


# ---------------------------------------------------------------- 整套动作（在机械臂线程里跑）
def job_open(w: Worker):
    v.open_jaws(Guard(w.arm, w))
    w.message = "夹爪已张开"


def job_scan(w: Worker):
    w.message = "扫描中"
    seen = {}
    w.balls = v.scan(Guard(w.arm, w), Feed(w), w.K, w.dist, w.speed, seen)
    w.vault = seen.get("vault")
    w.message = ("扫描完：" + "、".join(f"({b[0]:.0f}, {b[1]:.0f})" for b in w.balls)) if w.balls else "扫描完：没找到球"


def job_pick(w: Worker, rim):
    """rim 为 None：只夹最远的一个，提起，等松爪；否则夹全部球放进车斗。"""
    arm = Guard(w.arm, w)
    job_scan(w)
    if not w.balls:
        return
    start = v.pose_of(joints_now(arm))                  # 从现在的姿态出发，不先收回
    balls = sorted(w.balls, key=lambda b: -np.hypot(b[0], b[1]))
    moves = v.plan_all(balls[:1] if rim is None else balls, rim, w.speed, start)
    if not moves:
        w.message = "没有够得到的球"
        return
    w.message = f"开始夹，预计 {v.duration(moves):.0f} s"
    v.execute(arm, moves)
    if rim is not None:
        w.message = "全部跑完"
        return
    w.drop.clear()
    w.message = f"提起来了：手放球下面，按 O 松爪（{HOLD_S:.0f} 秒后自己松）"
    t0 = time.time()
    while not w.drop.is_set() and not w.quit.is_set() and time.time() - t0 < HOLD_S:
        time.sleep(0.05)
    w.arm.move(joint_to_servo(dataclasses.replace(moves[-1][0][-1], gripper=vision_pick.GRIPPER_OPEN)))
    w.message = "已松爪"


# ---------------------------------------------------------------- 窗口
class Window:
    def __init__(self, worker: Worker, rim=None):
        import tkinter as tk
        self.w, self.tk, self.rim = worker, tk, rim
        self.root = tk.Tk()
        self.root.title("MiniArm 点哪去哪")
        self.canvas = tk.Canvas(self.root, width=640, height=480, bg="black", cursor="crosshair")
        self.canvas.pack()
        self.modes = modes()
        self.mode = tk.StringVar(value=next(iter(self.modes)))
        row = tk.Frame(self.root); row.pack(fill="x", padx=8, pady=4)
        tk.Label(row, text="高度：").pack(side="left")
        for m in self.modes:
            tk.Radiobutton(row, text=m, value=m, variable=self.mode).pack(side="left")
        tk.Button(row, text="停 (空格)", bg="#c0392b", fg="white", command=self.halt).pack(side="right", padx=2)
        tk.Button(row, text="观察姿态 (V)", command=self.view).pack(side="right", padx=2)
        tk.Button(row, text="待机 (P)", command=self.park).pack(side="right", padx=2)
        tk.Button(row, text="右转 →", command=lambda: self.turn(-TURN_DEG)).pack(side="right", padx=2)
        tk.Button(row, text="← 左转", command=lambda: self.turn(TURN_DEG)).pack(side="right", padx=2)
        row2 = tk.Frame(self.root); row2.pack(fill="x", padx=8)
        tk.Button(row2, text="扫描", command=lambda: self.job("扫描", job_scan)).pack(side="left", padx=2)
        tk.Button(row2, text="夹最远的一个", command=lambda: self.job("夹一个", lambda w: job_pick(w, None))).pack(side="left", padx=2)
        tk.Button(row2, text="全部跑（放进车斗）" if rim is not None else "全部跑（要 --rim）",
                  state="normal" if rim is not None else "disabled",
                  command=lambda: self.job("全部跑", lambda w: job_pick(w, rim))).pack(side="left", padx=2)
        tk.Button(row2, text="松爪 (O)", command=self.release).pack(side="left", padx=2)
        self.info = tk.Label(self.root, anchor="w", justify="left"); self.info.pack(fill="x", padx=8)
        self.warn = tk.Label(self.root, anchor="w", fg="#c0392b"); self.warn.pack(fill="x", padx=8, pady=(0, 6))
        self.canvas.bind("<Button-1>", self.click)
        for key, f in (("<space>", self.halt), ("<Escape>", self.halt), ("<Left>", lambda: self.turn(TURN_DEG)),
                       ("<Right>", lambda: self.turn(-TURN_DEG)), ("v", self.view), ("p", self.park), ("o", self.release)):
            self.root.bind(key, lambda e, f=f: f())
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self.shown, self.image, self.target, self.target_text = -1, None, None, ""
        self.tick()

    def not_there(self):
        f = self.w.frame
        return f is not None and f.gap is not None and f.gap > GAP_STOP

    def halt(self):
        self.w.stop.set()
        self.w.message = "停"

    def job(self, name, f):
        if self.not_there():
            self.w.message = "机械臂没到位，不跑（看红字）"
            return
        self.w.ask(name, lambda: f(self.w))

    def release(self):
        self.w.drop.set()
        if not self.w.busy:
            self.w.ask("松爪", lambda: job_open(self.w))

    def view(self):
        def make():
            q0 = joints_now(self.w.arm)
            return v.route(q0, v.Pose(0.0, *v.LOOK), self.w.speed, vision_pick.GRIPPER_OPEN)
        self.w.ask("观察姿态", make)

    def park(self):
        self.w.ask("待机", lambda: v.route(joints_now(self.w.arm), v.PARK, self.w.speed, vision_pick.GRIPPER_OPEN))

    def turn(self, d):
        def make():
            q0 = joints_now(self.w.arm)
            p = v.pose_of(q0)
            z = max(p.z, v.HIGH_Z)
            tilt = p.tilt if z == p.z else v.best_tilt(p.phi, [lambda a: (p.r, z)], near=p.tilt)
            return v.route(q0, v.Pose(p.phi + d, p.r, z, tilt), self.w.speed, q0.gripper)
        self.w.ask("转底座", make)

    def click(self, e):
        f = self.w.frame
        if f is None or f.T is None:
            self.w.message = "这张画面没有位置，等下一张"
            return
        if self.not_there():
            self.w.message = "机械臂没到位，不移动（看红字）"
            return
        z_plane, z_tip = self.modes[self.mode.get()]
        try:
            p = click_point(f.T, self.w.K, self.w.dist, e.x, e.y, z_plane)
        except v.Unreachable as err:
            self.w.message = str(err)
            return
        self.target, self.target_text = p, f"({p[0]:.0f}, {p[1]:.0f})，指尖高 {z_tip:.0f}"
        self.w.ask(f"去 {self.target_text}", lambda: moves_to(joints_now(self.w.arm), p[0], p[1], z_tip, self.w.speed))

    def tick(self):
        import cv2
        f = self.w.frame
        if f is not None and self.w.count != self.shown:
            self.shown = self.w.count
            im = cv2.rotate(f.img, cv2.ROTATE_180)
            annotate(im, f, self.w.K, self.w.dist, self.w.vault)
            if self.target is not None and f.T is not None:
                px = project(f.T, self.w.K, self.w.dist, self.target)      # 目标点画在新画面里，能看出到没到
                if px is not None:
                    cv2.drawMarker(im, (int(px[0]), int(px[1])), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
            ok, png = cv2.imencode(".png", im)
            self.image = self.tk.PhotoImage(data=png.tobytes())
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor="nw", image=self.image)
        if f is not None:
            gap = "" if f.gap is None else f"，和指令差 {f.gap:.0f} mm"
            self.info.config(text=f"位置来源：{f.how}{gap}    目标：{self.target_text or '（还没点）'}\n{self.w.message}")
        else:
            self.info.config(text=self.w.message)
        self.warn.config(text=self.w.cam_error or ("机械臂没到位：先看电量、有没有卡住。现在点画面不会移动" if self.not_there() else ""))
        self.root.after(80, self.tick)


# ---------------------------------------------------------------- 主程序
class DemoArm:
    """--demo 用：记下指令，不连机械臂。"""
    sim = True

    def __init__(self):
        self.now = joint_to_servo(v.ik_tilt(v.Pose(0.0, *v.CARRY), vision_pick.GRIPPER_OPEN))
        self.sent = []

    def read(self):
        return self.now

    def move(self, s):
        self.now = s
        self.sent.append(s)

    def close(self):
        pass


def open_window(speed: float, rim=None) -> None:
    """真机：先开相机，再连机械臂，张开夹爪，开窗口。vault_2d --window 也用它。"""
    from scaffold.camera import Camera, load_lens
    if rim is not None:
        v.VAULT_H = rim
    v.load_tip_error(speed)
    K, dist = load_lens()
    cam = Camera()                                      # 先开相机：它启动可能让机械臂板子重启
    try:
        input("托住前臂，按 Enter 连接机械臂（它会去上次记录的姿态） ")
        arm = Arm()
    except BaseException:
        cam.close()
        raise
    worker = Worker(arm, cam, K, dist, speed)
    try:
        worker.start()
        worker.ask("张开夹爪", lambda: job_open(worker))
        Window(worker, rim).root.mainloop()
    finally:
        worker.close()
        cam.close()
        arm.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="实时画面，点哪去哪")
    ap.add_argument("--demo", help="用一张存好的照片试窗口，不连硬件")
    ap.add_argument("--speed", type=float, default=1.0, help="0.1 到 1")
    ap.add_argument("--rim", type=float, help="车斗边沿到纸面的高度 mm，给了才有“全部跑”")
    a = ap.parse_args()
    if not 0.1 <= a.speed <= 1.0:
        raise SystemExit("--speed 要在 0.1 到 1 之间")
    if not a.demo:
        open_window(a.speed, a.rim)
        return
    import cv2
    from pathlib import Path
    from scaffold.camera import load_lens
    K, dist = load_lens()
    img = cv2.rotate(cv2.imdecode(np.frombuffer(Path(a.demo).read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.ROTATE_180)
    worker = Worker(DemoArm(), None, K, dist, a.speed, picture=img)
    try:
        worker.start()
        Window(worker, a.rim).root.mainloop()
    finally:
        worker.close()


if __name__ == "__main__":
    main()
