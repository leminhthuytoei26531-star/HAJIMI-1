"""Load the supplied serial firmware onto the arm's camera (Hiwonder ESP32S3-Cam), once per camera, then check it.

The camera arrives with Hiwonder's Wi-Fi firmware. camera_firmware.bin, beside this file, replaces it with
the supplied serial firmware, which sends 320x240 pictures down the camera's USB-C cable for the program to read.

    python3 -m scaffold.flash_camera              # find the camera, load the firmware, check a picture arrives
    python3 -m scaffold.flash_camera --check      # only check that a picture arrives
    python3 -m scaffold.flash_camera --port COM7  # if more than one USB device is plugged in

Plug in the camera's cable only: unplug the arm's USB cable first. Some arms' Arduino boards use the same
USB chip as the camera (CH340), so the program cannot tell them apart. Needs the esptool library:
python3 -m pip install esptool. Loading takes under a minute and can be repeated if it is interrupted.

camera_firmware.bin is built from the supplied tools/usb_camera/usb_camera.ino (rebuilt 2 Nov 2026)
and merged with esptool merge-bin (bootloader 0x0, partitions 0x8000, boot_app0 0xe000, app 0x10000).
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

FIRMWARE = Path(__file__).with_name("camera_firmware.bin")
CHECK_PICTURE = Path(__file__).resolve().parent.parent / "out" / "camera_check.jpg"
FLASH_BAUD = 230_400    # macOS's built-in CH340 driver garbles faster speeds; esptool checks every block anyway
CAMERA_BAUD = 230_400   # the firmware's picture speed
MARK = b"MACM"
HEAD = struct.Struct("<4sIIHH")   # marker, payload length, frame number, width, height (0, 0 for a status message)
# The first picture after power-up is green and banded while the camera's automatic colour and exposure
# settle; by the fifth (about 2 s) it is steady (measured 3 Nov 2026). The check saves the fifth.
SETTLE = 5


def find_port() -> str | None:
    """The one USB serial port plugged in, or None (with a message) if there are none or several."""
    from serial.tools import list_ports
    usb = [p for p in list_ports.comports() if p.vid is not None]
    if len(usb) == 1:
        return usb[0].device
    if not usb:
        print("No USB device found. Is the camera's USB-C cable plugged into the laptop? Some USB-C cables carry\n"
              "power only: try another cable. On Windows, see whether Device Manager > Ports lists a CH340 port;\n"
              "if it does not, install the CH340 driver.")
    else:
        print("More than one USB device is plugged in:")
        for p in usb:
            print(f"    {p.device}    {p.description}")
        print("Unplug everything except the camera (the arm too), or name the port: --port <name>")
    return None


def load(port: str) -> bool:
    try:
        import esptool
    except ImportError:
        print("esptool is missing. Type:  python3 -m pip install esptool   (Windows: python -m pip install esptool)")
        return False
    if int(esptool.__version__.split(".")[0]) < 5:
        print(f"esptool {esptool.__version__} is too old. Type:  python3 -m pip install --upgrade esptool")
        return False
    print(f"Loading the camera firmware through {port}. Do not unplug the camera until this finishes.")
    try:
        # --after no-reset: the reset line can leave this board waiting in its loader, so the operator
        # replugs the cable instead (the camera then starts the new firmware from power-up).
        esptool.main(["--chip", "esp32s3", "--port", port, "--baud", str(FLASH_BAUD), "--after", "no-reset",
                      "write-flash", "0x0", str(FIRMWARE)])
    except Exception as e:    # esptool raises FatalError and serial errors with its own explanation
        print(f"\nLoading did not finish: {e}\nUnplug the camera, plug it back in, and run this again. "
              "If it fails repeatedly, verify the USB port and the camera connection.")
        return False
    except SystemExit as e:   # esptool exits on bad arguments or a port it cannot open
        if e.code:
            print("\nLoading did not finish. Unplug the camera, plug it back in, and run this again.")
            return False
    return True


def check(port: str, wait: float = 10.0) -> bool:
    """Wait for the camera's pictures; save the SETTLE-th to out/camera_check.jpg."""
    import serial
    sp = serial.Serial()
    sp.port, sp.baudrate, sp.timeout = port, CAMERA_BAUD, 0.2
    # Leave the reset lines off: switching them can restart the camera into its loader (no pictures)
    # until the cable is replugged.
    sp.dtr = False
    sp.rts = False
    sp.open()
    buf, t0, pictures = bytearray(), time.time(), 0
    try:
        while time.time() - t0 < wait:
            buf += sp.read(max(1, sp.in_waiting))
            i = buf.find(MARK)
            if i < 0:
                del buf[: max(0, len(buf) - 3)]
                continue
            del buf[:i]
            if len(buf) < HEAD.size:
                continue
            _, n, _, w, h = HEAD.unpack_from(buf)
            if n > 400_000 or w > 1600 or h > 1200:   # not a real header: look further on
                del buf[:4]
                continue
            if len(buf) < HEAD.size + n:
                continue
            payload = bytes(buf[HEAD.size: HEAD.size + n])
            del buf[: HEAD.size + n]
            if w and payload[:2] == b"\xff\xd8":      # a JPEG picture, not a status message
                pictures += 1
                if pictures < SETTLE:
                    continue
                CHECK_PICTURE.parent.mkdir(exist_ok=True)
                CHECK_PICTURE.write_bytes(payload)
                print(f"Camera working: a {w}x{h} picture arrived after {time.time() - t0:.1f} s.")
                print(f"It is saved as {CHECK_PICTURE}: open it to see what the camera sees.")
                return True
    finally:
        sp.close()
    print(f"No picture in {wait:.0f} s. Unplug the camera, plug it back in, and run "
          "python3 -m scaffold.flash_camera --check. If there is still none, run the loading again "
          "(python3 -m scaffold.flash_camera).")
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", help="the camera's port, if more than one USB device is plugged in")
    ap.add_argument("--check", action="store_true", help="only check that a picture arrives")
    a = ap.parse_args()
    port = a.port or find_port()
    if not port:
        return 1
    if not a.check:
        if not load(port):
            return 1
        input("\nLoaded. Unplug the camera's cable, plug it back in, then press Enter here.")
        time.sleep(2)                                   # the port reappears a moment after replugging
        port = a.port or find_port()
        if not port:
            return 1
    return 0 if check(port) else 1


if __name__ == "__main__":
    sys.exit(main())
