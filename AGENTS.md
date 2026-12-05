# MiniArm development guidelines

Read the related modules before changing the motion or calibration code.
Describe the planned edits and get approval before modifying project files.

- Use `ARM_SIM=1` for development checks. Get explicit approval before
  operating the real arm or changing the local machine settings.
- Use `Arm.move`, `Arm.home`, and `Arm.read` for servo interaction. Keep hardware
  access in the supplied driver in `scaffold/arm.py`.
- Use measured dimensions, offsets, joint directions, and camera positions.
  Mark unknown calibration values for measurement.
- Explain proposed changes and their assumptions. State coordinate frame,
  rotation, unit, and multiplication conventions where they affect a result.
