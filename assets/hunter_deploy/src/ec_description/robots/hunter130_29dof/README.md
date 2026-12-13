# Hunter130 29DoF

This model uses the [Hunter130 25DoF body and upper arms](../hunter130_25dof/README.md).

## Modifications by milkyway2049 on 2026-12-01

The Hunter130S forearms mount at the Hunter130 elbow joints. The Hunter130 elbow axes,
limits and effort caps are shared by both Hunter130 variants. On the 29-DoF
variant the links from the elbow output through the hand use Hunter130S
geometry and inertias. All three wrist joints use the Hunter130S limits.

The two Hunter130S roll origins differ by 2 mm along their rotation axes.
Both origins are expressed at 109.9 mm along the forearm's local X axis.
The roll meshes, centers of mass and pitch mounts are re-expressed in those
frames, preserving the Hunter130S geometry through the full wrist motion.
The 29-DoF model is a derived assembly based on these source models.

The STL files come from the Hunter130 and Hunter130S source mesh directories
and use the repository's existing filenames. The MJCF loads binary MuJoCo mesh
copies of the five Hunter130 STL files that exceed MuJoCo's triangle limit. Their
vertex coordinates and faces are preserved. The MJCF also uses the Hunter130 torso
mesh for collision, which keeps the torso collision shape clear of the
Hunter130S forearms in the default stance.

In this simulator the MJCF references the bundled Hunter130 25DoF meshes and
Hunter130S forearm meshes directly. The geometry and inertias match the model
in HunterOpensource/amp at revision `053c6dd62797`.

## Licensing

The model files in this directory are distributed under [BSD-3-Clause](LICENSE)
with permission from the asset rights holders. The [Hunter130S source notes](../hunter130s/README.md)
document the source of the forearm assets.
