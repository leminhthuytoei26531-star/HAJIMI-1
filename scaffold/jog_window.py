"""The Cartesian jog window: shows the arm and moves its jaw tips at a set velocity.

You do not need to change this file. Your app/jacobian_jog.py opens the window and gives it
your step function; every time step (DT seconds) the window asks that function for the next joint
angles and sends them to the arm through scaffold/arm.py.

Controls (click on the window first, so that it receives the keys):
    Right / Left arrow    jaw tips along +xB / -xB
    Up / Down arrow       jaw tips along +yB / -yB
    W / S                 jaw tips up (+zB) / down (-zB)
    Space or Esc          stop
    x, y, z boxes and Go  move the jaw tips in a straight line to the typed point, then stop

A key starts a jog that continues until you press Space or Esc, another key, or the step
function refuses a step (the status line then says why).
"""
from __future__ import annotations

from typing import Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, TextBox

from scaffold.arm import Arm, JointAngles, ServoAngles

# Matplotlib uses some of these keys for its own toolbar (left and right arrows, s for save).
# Remove them so that they only jog the arm.
_OURS = {"left", "right", "up", "down", "w", "s", " ", "escape"}
for _name in list(matplotlib.rcParams):
    if _name.startswith("keymap."):
        matplotlib.rcParams[_name] = [k for k in matplotlib.rcParams[_name] if k not in _OURS]

KEYS = {"right": (1, 0, 0), "left": (-1, 0, 0), "up": (0, 1, 0), "down": (0, -1, 0),
        "w": (0, 0, 1), "s": (0, 0, -1)}

# step(q, v, dt) returns (new joint angles or None if the step is refused,
# joint rates in degrees per second for the status line, a note or None).
StepFn = Callable[[JointAngles, np.ndarray, float], tuple]


def straight_line(q: JointAngles, target: np.ndarray, step: StepFn, tip: Callable,
                  speed: float, dt: float, max_steps: int = 2000):
    """Move the jaw tips from tip(q) to target in a straight line at speed, without a window.

    Returns the list of (q, rates, note) after each time step, ending at the target or at the first
    refused step. Used by the window's Go button and by the --test checks.
    """
    out = []
    for _ in range(max_steps):
        d = np.asarray(target, float) - tip(q)
        dist = np.linalg.norm(d)
        if dist < 0.05:
            break
        v = d / dt if dist < speed * dt else speed * d / dist
        q_new, rates, note = step(q, v, dt)
        out.append((q_new, rates, note))
        if q_new is None:
            break
        q = q_new
    return out


class JogWindow:
    """Top view and side view of the arm, a jaw-tip trace, controls and a status line."""

    def __init__(self, arm: Arm, q: JointAngles, step: StepFn, tip: Callable,
                 points: Callable, to_servo: Callable[[JointAngles], ServoAngles],
                 det: Callable[[JointAngles], float], speed: float = 10.0, dt: float = 0.1):
        self.arm, self.q, self.step, self.tip = arm, q, step, tip
        self.points, self.to_servo, self.det = points, to_servo, det
        self.speed, self.dt = speed, dt
        self.v = np.zeros(3)          # jaw-tip velocity being commanded, mm/s
        self.target = None            # Go target, or None
        self.rates = np.zeros(4)
        self.note = "ready: press an arrow key, W or S, or type a point and press Go"
        self.trace = [self.tip(q)]
        self._build()

    # ---- window -------------------------------------------------------------------------
    def _build(self) -> None:
        self.fig = plt.figure("MiniArm jog window", figsize=(11, 6.5))
        self.ax_top = self.fig.add_axes([0.06, 0.30, 0.40, 0.62])
        self.ax_side = self.fig.add_axes([0.55, 0.30, 0.40, 0.62])
        for ax, title, xl, yl in ((self.ax_top, "Top view", "xB (mm)", "yB (mm)"),
                                  (self.ax_side, "Side view (the arm's plane)", "r, from the base axis (mm)", "zB (mm)")):
            ax.set_title(title)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
        self.ax_top.set_xlim(-160, 160)
        self.ax_top.set_ylim(-40, 180)
        self.ax_side.set_xlim(-20, 200)
        self.ax_side.set_ylim(-30, 340)
        self.ax_side.axhline(0, ls="--", color="0.5", lw=0.8)
        self.ax_side.axhline(-16, color="0.3", lw=1.2)
        self.ax_side.text(195, 4, "z = 0", ha="right", fontsize=8, color="0.4")
        self.ax_side.text(195, -28, "mat", ha="right", fontsize=8, color="0.4")
        self.top_arm, = self.ax_top.plot([], [], "-o", color="0.2", lw=3, ms=5)
        self.top_trace, = self.ax_top.plot([], [], "-", color="tab:red", lw=1)
        self.side_arm, = self.ax_side.plot([], [], "-o", color="0.2", lw=3, ms=5)
        self.side_trace, = self.ax_side.plot([], [], "-", color="tab:red", lw=1)
        self.status = self.fig.text(0.06, 0.19, "", family="monospace", fontsize=9, va="top")

        self.boxes = []
        for i, (label, val) in enumerate(zip("xyz", self.tip(self.q))):
            box = TextBox(self.fig.add_axes([0.10 + 0.15 * i, 0.04, 0.07, 0.05]), f"{label} (mm) ",
                          initial=f"{val:.0f}")
            self.boxes.append(box)
        self.go = Button(self.fig.add_axes([0.55, 0.04, 0.07, 0.05]), "Go")
        self.go.on_clicked(self._on_go)
        self.stop_button = Button(self.fig.add_axes([0.64, 0.04, 0.07, 0.05]), "Stop")
        self.stop_button.on_clicked(lambda _e: self.stop("stopped"))
        self.fig.text(0.74, 0.065, "Arrows: x, y   W/S: z   Space: stop", fontsize=9, va="center")
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._draw()

    def _on_key(self, event) -> None:
        if any(b.capturekeystrokes for b in self.boxes):
            return  # the key is being typed into a box
        key = (event.key or "").lower()
        if key in (" ", "escape"):
            self.stop("stopped")
        elif key in KEYS:
            self.target = None
            self.v = self.speed * np.array(KEYS[key], float)
            self.note = f"jogging {key}"

    def _on_go(self, _event) -> None:
        try:
            self.target = np.array([float(b.text) for b in self.boxes])
        except ValueError:
            self.stop("Go: type a number in each of x, y and z")
            return
        self.v = np.zeros(3)
        self.note = f"going to {np.round(self.target, 1)}"

    def stop(self, note: str, keep_rates: bool = False) -> None:
        self.v = np.zeros(3)
        self.target = None
        if not keep_rates:
            self.rates = np.zeros(4)
        self.note = note

    # ---- one time step --------------------------------------------------------------------
    def time_step(self) -> None:
        v = self.v
        if self.target is not None:
            d = self.target - self.tip(self.q)
            dist = np.linalg.norm(d)
            if dist < 0.05:
                self.stop(f"arrived at {np.round(self.target, 1)}")
                v = np.zeros(3)
            else:
                v = d / self.dt if dist < self.speed * self.dt else self.speed * d / dist
        if np.any(v):
            q_new, rates, note = self.step(self.q, v, self.dt)
            if q_new is None:
                self.stop(note or "refused", keep_rates=True)  # keep the last rates on show
            else:
                try:
                    self._send(q_new)
                except ValueError as e:  # outside the servo limits in scaffold/arm.py
                    self.stop(f"refused by the arm driver: {e}")
                else:
                    self.q, self.rates = q_new, np.asarray(rates, float)
                    if note:
                        self.note = note
                    self.trace.append(self.tip(q_new))
        self._draw()

    def _send(self, q: JointAngles) -> None:
        s = self.to_servo(q)
        if self.arm.sim:
            self.arm._check(s)              # same limits as the real arm,
            self.arm._current = s.as_dict()  # without printing every time step
        else:
            self.arm.move(s)

    def _draw(self) -> None:
        p = np.array(self.points(self.q))
        t = np.array(self.trace)
        self.top_arm.set_data(p[:, 0], p[:, 1])
        self.top_trace.set_data(t[:, 0], t[:, 1])
        self.side_arm.set_data(np.hypot(p[:, 0], p[:, 1]), p[:, 2])
        self.side_trace.set_data(np.hypot(t[:, 0], t[:, 1]), t[:, 2])
        x, y, z = self.tip(self.q)
        r = self.rates
        self.status.set_text(
            f"jaw tips  x = {x:7.1f}   y = {y:7.1f}   z = {z:7.1f} mm      det J = {self.det(self.q):10.0f}\n"
            f"joint rates needed (deg/s)  base {r[0]:6.1f}   shoulder {r[1]:6.1f}   elbow {r[2]:6.1f}   wrist {r[3]:6.1f}\n"
            f"{self.note}")
        self.fig.canvas.draw_idle()

    def run(self) -> None:
        """Open the window and take a time step every dt seconds until it is closed."""
        timer = self.fig.canvas.new_timer(interval=int(self.dt * 1000))
        timer.add_callback(self.time_step)
        timer.start()
        plt.show()
