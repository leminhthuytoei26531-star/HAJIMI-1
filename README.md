# MiniArm Vision-Guided Pick and Place

A Python project for a five-servo robotic arm with a wrist-mounted camera. It
uses fiducial markers to locate the camera in the workspace, detects objects
in the image, and plans motions to pick them up and place them in a bin.

![Camera view of yellow balls and the blue drop bin on the marker board](examples/captures/scan_2.jpg)

## Run a demonstration

Follow the [setup guide](SETUP.md) to install the dependencies and create your
local settings. Start with `ARM_SIM=1` in `.env`.

```sh
python -m scaffold.arm --home
python -X utf8 -m app.vault_2d test
python -X utf8 -m app.vault_2d plan --ball 0 100 --rim 50
```

The first command checks the simulator. The next two exercise the motion
planner offline. In the last command, `--ball` specifies the object centre in
base coordinates and `--rim` specifies the bin rim height above the work
surface, both in millimetres.

For a camera preview using a recorded image and a simulated arm, run:

```sh
python -m app.click_2d --demo examples/captures/scan_2.jpg
```

## Project layout

| Location | Role |
| --- | --- |
| `app/forward_kinematics.py` and `app/inverse_kinematics.py` | Convert between joint angles and jaw-tip positions |
| `app/jacobian_jog.py` | Jog in Cartesian space with joint-rate and reach checks |
| `app/camera.py` and `app/markers_2d.py` | Camera pose, object detection, and workspace coordinates |
| `app/vault_2d.py` and `app/click_2d.py` | Scan, plan, pick, place, and preview |
| `scaffold/` | Supplied arm driver, camera utilities, and camera firmware |
| `examples/` | Recorded camera frames and example calibration data |

Calibrate the lens and check the servo offsets for your own arm before
running physical pick-and-place motions. The application writes local
calibration and run data to `out/`.
