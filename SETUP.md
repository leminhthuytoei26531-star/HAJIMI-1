# MiniArm setup

## Python environment

Use Python 3.10 or newer. Open PowerShell or a terminal in the project root
and create an environment:

```sh
python -m venv .venv
```

On Windows, activate it and copy the settings template in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

On macOS or Linux, use:

```sh
source .venv/bin/activate
cp .env.example .env
```

Create `.env` only on first setup so your existing settings are preserved.
Install the Python dependencies:

```sh
python -m pip install numpy matplotlib pyserial pyfirmata2 opencv-python
```

The interactive windows use Tk, so use a Python installation with Tk support
if you plan to use the GUI.

## Simulator check

Use `ARM_SIM=1` in `.env` and leave `ARM_PORT` empty. Run:

```sh
python -m scaffold.arm --home
```

Look for `SIMULATOR` and `SIM move` in the output. The simulator prints the
joint commands. Try the offline examples in [README.md](README.md) next.

## Device setup

The arm driver expects an Arduino Uno with StandardFirmata already installed.
With the arm's battery box off, connect the Uno's square USB socket to the
computer, then switch on the battery. The driver can detect the port when
`ARM_PORT` is empty. To select it manually, use the Arduino port shown in
Windows Device Manager or a serial device such as `/dev/cu.usbmodem…` on macOS.

Use `ARM_SIM=0` only when you intend to move the physical arm. Clear the
workspace and keep hands and cables out of the motion range when running
`python -m scaffold.arm --home`. Leave StandardFirmata on the Uno.

Set `CAMERA_PORT` if the camera's USB serial port cannot be detected. For a
camera already running the supplied serial firmware, check its output with
`python -m scaffold.flash_camera --check`. To load the supplied camera
firmware, disconnect the arm's USB cable first so the devices cannot be
mistaken for one another. Install `esptool>=5` and run
`python -m scaffold.flash_camera` with the camera connected.

With the lens target in view, run `python -m scaffold.calibrate_lens` to save
your camera calibration to `out/lens.json`. The files in `examples/` show the
recorded setup. Use your own measurements for physical runs.
