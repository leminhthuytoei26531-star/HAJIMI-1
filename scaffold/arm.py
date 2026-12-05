"""The arm driver: the only code that talks to the MiniArm's servos.

The Uno runs StandardFirmata (uploaded once by the TA). This file sends servo
commands to it over USB through the pyfirmata2 library. With ARM_SIM=1 in .env
no arm is needed: every command is printed instead of sent.

Servo pins and ranges are those of the 2024 MiniArm program
(miniarm_project_fall24.ino, servoPins = {7, 6, 5, 4, 3} indexed gripper, wrist, elbow,
shoulder, base): base 3, shoulder 4, elbow 5, wrist 6, gripper 7. Checked on an arm on 22 Sep 2026.
The gripper servo receives 180 - opening (fully open at 170, gripper 10; closed near 80), as in the 2024 program.

Usage from your code:

    from scaffold.arm import Arm, ServoAngles
    arm = Arm()
    arm.move(ServoAngles(base=90, shoulder=90, elbow=90, wrist=90, gripper=10))
    arm.home()
    arm.close()

From a terminal, to send fixed commands for direct calibration:

    python3 -m scaffold.arm --command base=90 shoulder=90 elbow=90 wrist=90 gripper=10
    python3 -m scaffold.arm --jog          # then type  shoulder 95  and so on; q quits
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, fields

from scaffold import config

NAMES = ("base", "shoulder", "elbow", "wrist", "gripper")
PINS = {"base": 3, "shoulder": 4, "elbow": 5, "wrist": 6, "gripper": 7}
# Soft limits: a servo command outside these ranges is refused, never clamped.
# The gripper stops at 10 (open), not 0: with the 500 to 2500 microsecond range, 0 drives the gripper
# servo past the jaws' open stop and it stalls and heats up; 10 is about where the old range opened it.
LIMITS = {"gripper": (10, 100), "wrist": (0, 360), "elbow": (0, 360),
          "shoulder": (0, 360), "base": (0, 360)}
HOME = {"base": 90, "shoulder": 90, "elbow": 90, "wrist": 90, "gripper": 10}
# Pulse range in microseconds for 0 to 180, as in the 2024 program (servos[i].attach(pin, 500, 2500)).
# get_pin("d:n:s") would use the Arduino default of 544 to 2400, and every joint would turn about
# 7% less than commanded (fixed 7 Oct 2026).
PULSE_US = (500, 2500)
STEP_DEG = 2.0        # largest change per step, degrees
STEP_SECONDS = 0.02   # time between steps
# The last commands sent to the real arm, kept between runs. Hobby servos cannot report
# where they are, so without this every new run would start by sending HOME, and the arm
# would snap to 90 before moving to the new command.
LAST_POSE = config.OUT / "last_pose.json"


@dataclass
class JointAngles:
    """Joint angles in degrees, zero at the zero pose, and gripper opening 10 (open) to 100 (closed)."""
    base: float
    shoulder: float
    elbow: float
    wrist: float
    gripper: float


@dataclass
class ServoAngles:
    """Servo commands, 0 to 180 (gripper 10 to 100), in the order base, shoulder, elbow, wrist, gripper."""
    base: float
    shoulder: float
    elbow: float
    wrist: float
    gripper: float

    def as_dict(self) -> dict[str, float]:
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}


def _servo_value(name: str, value: float) -> int:
    """The whole-degree value sent to the servo. pyfirmata2 cuts off the decimals, so round first.

    The gripper servo is fitted the other way round: 180 is fully open, about 80
    fully closed. The 2024 program wrote 180 - angle to it, and so does this
    driver, so that a low gripper opening means open (10 is fully open) and 100 means closed.
    """
    return int(round(180 - value if name == "gripper" else value))


def _find_arm_port() -> str:
    """The arm's USB port when ARM_PORT is blank: the one USB serial device, or, with the gripper camera also plugged
    in, the one that is not the camera. pyfirmata2's own detection takes the last device listed, which can be the
    camera: sending arm commands there does nothing, and opening it restarts the camera."""
    import os
    from serial.tools import list_ports
    cam = os.environ.get("CAMERA_PORT", "").strip()
    ports = [p for p in list_ports.comports() if p.vid is not None and p.device != cam]
    found = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
    if not ports:
        raise SystemExit("No USB device found: is the arm's USB cable in?")
    for keep in (lambda p: True, lambda p: p.vid in (0x2341, 0x2A03), lambda p: p.vid != 0x1A86):
        pick = [p for p in ports if keep(p)]     # all devices; Arduino boards; anything but a CH340 (the camera)
        if len(pick) == 1:
            return pick[0].device
    raise SystemExit("Cannot tell which USB port is the arm. Add a line ARM_PORT=<port> to your .env file. "
                     f"Ports found: {found}. Unplug the arm's cable to see which one disappears.")


def _load_last_pose() -> dict[str, float] | None:
    """The last commands sent to the real arm, or None if there is no readable saved pose.

    Values outside the limits are pulled into range (for example a gripper 0 saved
    before 10 Oct 2026 becomes 10); the other values are kept as saved.
    """
    try:
        saved = json.loads(LAST_POSE.read_text())
        pose = {name: float(saved[name]) for name in NAMES}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # Clamp rather than discard: discarding a file with one out-of-range value (every file
    # saved before the gripper minimum became 10) would start from HOME, and an arm left in
    # a bent pose would jump to HOME at connect. Clamping keeps the four joints where they are.
    for name, value in pose.items():
        lo, hi = LIMITS[name]
        pose[name] = float(min(hi, max(lo, value)))
    return pose


def _save_last_pose(pose: dict[str, float]) -> None:
    try:
        LAST_POSE.write_text(json.dumps({k: round(v, 3) for k, v in pose.items()}))
    except OSError:
        pass  # not being able to save only means the next run starts from HOME


class Arm:
    """One MiniArm. Refuses commands outside its soft limits and moves in small steps (a speed limit)."""

    def __init__(self, sim: bool | None = None, port: str | None = None):
        self.sim = config.ARM_SIM if sim is None else sim
        self._board = None
        self._servos = {}
        self._current = dict(HOME)
        if self.sim:
            print("SIMULATOR: ARM_SIM=1 in .env, so no arm is connected and nothing will move. "
                  "Set ARM_SIM=0 to drive the real arm.", file=sys.stderr)
        if not self.sim:
            import pyfirmata2  # only needed with a real arm
            port = port or config.ARM_PORT or _find_arm_port()
            self._board = pyfirmata2.Arduino(port)
            # Start from the pose the arm was last sent to, so it does not move on start-up.
            # With no saved pose (first run, or out/ emptied), start from HOME.
            self._current = _load_last_pose() or dict(HOME)
            # Each servo is configured at its starting command, so it does not jump on start-up. One at a time,
            # 0.3 s apart: all of them pulling back at once (the arm sags while the board restarts) can draw enough
            # from the battery to reset the board again, and the arm then stays limp.
            for name, pin in PINS.items():
                self._board.servo_config(pin, min_pulse=PULSE_US[0], max_pulse=PULSE_US[1],
                                         angle=_servo_value(name, self._current[name]))
                self._servos[name] = self._board.digital[pin]
                time.sleep(0.3)
            self._write_all(self._current)
            time.sleep(0.5)

    def _check(self, s: ServoAngles) -> dict[str, float]:
        cmd = s.as_dict()
        for name, value in cmd.items():
            lo, hi = LIMITS[name]
            if not (lo <= value <= hi):
                hint = " (10 is fully open; 0 is no longer accepted)" if name == "gripper" and value < lo else ""
                raise ValueError(f"{name} command {value} is outside {lo} to {hi}; nothing sent{hint}")
        return cmd

    def _write_all(self, cmd: dict[str, float]) -> None:
        for name, value in cmd.items():
            if self.sim:
                continue
            self._servos[name].write(_servo_value(name, value))

    def move(self, s: ServoAngles) -> None:
        """Move to the servo commands in s, in steps of STEP_DEG every STEP_SECONDS."""
        target = self._check(s)
        if self.sim:
            print("SIM move ->", {k: round(v, 1) for k, v in target.items()})
            self._current = target
            return
        while True:
            done = True
            for name in NAMES:
                d = target[name] - self._current[name]
                if abs(d) > 1e-6:
                    done = False
                    step = max(-STEP_DEG, min(STEP_DEG, d))
                    self._current[name] += step
            self._write_all(self._current)
            if done:
                break
            time.sleep(STEP_SECONDS)
        _save_last_pose(self._current)

    def home(self) -> None:
        """Go to the 2024 home commands (all servos 90, gripper open)."""
        self.move(ServoAngles(**HOME))

    def read(self) -> ServoAngles:
        """The last commands sent. Hobby servos do not report their position."""
        return ServoAngles(**self._current)

    def close(self) -> None:
        """Close the USB connection but leave the servos attached.

        pyfirmata2's own exit() detaches every servo, so the Uno stops sending pulses and
        some servo models (on this arm, the elbow and wrist) go limp. Closing only the
        serial port leaves StandardFirmata sending the last commands: every joint holds
        its position until the battery box is switched off.
        """
        if self._board is not None:
            try:
                self._board.samplingOff()
            except Exception:
                pass
            sp = getattr(self._board, "sp", None)
            if sp is not None:
                sp.close()
            # Board.__del__ calls self.exit() again during garbage collection.
            # Cleanup is complete: prevent that instance from trying to detach
            # servos by writing to the now-closed port. Leave other boards alone.
            self._board.exit = lambda: None
            self._board = None


def _main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Send fixed servo commands through the arm driver.")
    p.add_argument("--command", nargs="+", metavar="name=deg",
                   help="for example base=90 shoulder=92 elbow=90 wrist=90 gripper=10")
    p.add_argument("--home", action="store_true", help="go to the home commands")
    p.add_argument("--jog", "--nudge", dest="jog", action="store_true",
                   help="interactive: type 'shoulder 95' to send one command, 'q' to quit (calibration)")
    a = p.parse_args(argv)
    arm = Arm()
    try:
        if a.jog:
            print("jog: type a joint and a servo command, for example  shoulder 95   then Enter. q quits.")
            cmd = dict(arm.read().as_dict())
            while True:
                try:
                    line = input("> ").split()
                except EOFError:
                    break
                if not line or line[0] == "q":
                    break
                if len(line) != 2 or line[0] not in NAMES:
                    print(f"use: <joint> <command>, joints are {NAMES}")
                    continue
                try:
                    trial = dict(cmd)  # keep cmd unchanged if the command is refused
                    trial[line[0]] = float(line[1])
                    arm.move(ServoAngles(**trial))
                    cmd = trial
                    print("now:", arm.read())
                except ValueError as e:
                    print("refused:", e)
            return 0
        if a.home or not a.command:
            arm.home()
        if a.command:
            cmd = dict(HOME)
            for item in a.command:
                name, _, value = item.partition("=")
                if name not in NAMES:
                    p.error(f"unknown joint {name}; use one of {NAMES}")
                cmd[name] = float(value)
            try:
                arm.move(ServoAngles(**cmd))
            except ValueError as e:
                print("refused:", e)
                return 1
        print("sent:", arm.read())
    finally:
        arm.close()
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
