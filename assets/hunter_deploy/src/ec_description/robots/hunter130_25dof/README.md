# Hunter130 25DoF

The original URDF and STL meshes come from EncosTech at [revision e97e7db4](https://github.com/EncosTech/hunter130_hardware/tree/e97e7db4c9fcedb6fa9871b72896e7d866e643c2/URDF).

## Modifications by milkyway2049 on 2026-12-01

The STL files match the upstream files. The URDF uses the repository's model
name and the upstream parameters. For the pelvis, torso, hip yaw and waist yaw,
the MJCF loads binary MuJoCo meshes because those
STL files exceed the reader's triangle limit. The binary meshes preserve the
original vertex coordinates and faces.

The MJCF uses the URDF's links, inertias, joint frames, limits and visual meshes.
It adds a floating base, foot and IMU sites, sensors, and self-collision
exclusions. Training uses primitive collision shapes for the pelvis, legs and
waist, and mesh collision shapes for the arms and feet.

The simulator bundles the MJCF and the meshes it references from
HunterOpensource/amp at revision `053c6dd62797`. Its `motors.json` follows the
25DoF configuration in that revision, using the Hunter130 motor parameters
for the 25 installed joints and the effort limits from this MJCF.

## Licensing

The model files in this directory are distributed under [BSD-3-Clause](LICENSE)
with permission from the asset rights holders.
