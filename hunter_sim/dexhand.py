"""Mount the mirrored EC-DexHand v2 URDFs on the Hunter130S wrist yaw axes."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj

DEXHAND_ROBOT = "hunter130s_dexhand"
VARIANT_DIR = Path(__file__).resolve().parents[1] / "assets/hunter130s_dexhand"
HAND_PACKAGE = VARIANT_DIR / "ec_dexhand_v2"


def mount_hands(spec: mj.MjSpec) -> None:
    spec.modelname = DEXHAND_ROBOT
    spec.compiler.inertiafromgeom = mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_AUTO
    for side, quat in (
        ("left", (0.5, -0.5, 0.5, -0.5)),
        ("right", (0.5, 0.5, 0.5, 0.5)),
    ):
        wrist = spec.body(f"{side}_wrist_yaw_link")
        # The original STL has two disconnected shells: flange and rigid hand.
        # Use the flange alone and infer its inertia from the solid metal mesh.
        mesh = spec.mesh(wrist.name)
        mesh.file = str(VARIANT_DIR / "mounts" / f"{side}_wrist_mount.stl")
        mesh.inertia = mj.mjtMeshInertia.mjMESH_INERTIA_EXACT
        wrist.explicitinertial = False
        wrist.ipos[0] = float("nan")
        spec.geom(wrist.name + "_collision").density = 2700

        urdf = ET.parse(HAND_PACKAGE / "urdf" / f"EC-DH2-{side}-hand-exterior.urdf")
        mujoco_options = ET.SubElement(urdf.getroot(), "mujoco")
        ET.SubElement(mujoco_options, "compiler", discardvisual="false")
        hand = mj.MjSpec.from_string(ET.tostring(urdf.getroot(), encoding="unicode"))
        for mesh in hand.meshes:
            relative = mesh.file.removeprefix("package://ec_dexhand_description/")
            mesh.file = str(HAND_PACKAGE / relative)
        for body in hand.bodies:
            for geom in body.geoms:
                visual = geom.contype == 0
                geom.group = 2 if visual else 3
                geom.name = body.name + ("_visual" if visual else "_collision")
        # Convex collision meshes cover the sockets containing these links.
        # Exclude the embedded knuckles while retaining fingertip/palm contact.
        for knuckle in (
            "thumb_1",
            "thumb_2",
            "finger_2",
            "finger2_2",
            "finger3_2",
            "finger4_2",
        ):
            hand.add_exclude(bodyname1="base_link", bodyname2=knuckle)

        for joint in hand.joints:
            # The URDF supplies travel limits but no motor ratings. These are
            # simulation servo parameters shared by the finger joints.
            joint.armature = 0.0003
            actuator = hand.add_actuator(
                name=joint.name, trntype=mj.mjtTrn.mjTRN_JOINT, target=joint.name
            )
            actuator.set_to_position(2.0, 0.05)
            actuator.ctrllimited = True
            actuator.ctrlrange = joint.range
            actuator.forcelimited = True
            actuator.forcerange = (-0.8, 0.8)

        # Distal pad centers from the URDF tip meshes, mirrored across local Y.
        lateral = -1 if side == "left" else 1
        for tip in ("thumb_4", "finger_4", "finger2_4", "finger3_4", "finger4_4"):
            thumb = tip == "thumb_4"
            hand.body(tip).add_site(
                name=tip + "_tip",
                pos=(0, lateral * (0.0126 if thumb else 0.008), 0.0265),
                size=(0.001, 0, 0),
                group=5,
            )

        # Hand +Z follows forearm +X, with both thumbs up and palms facing in.
        # Flange face at X=45 mm meets the URDF base face at local Z=-5 mm.
        mount = wrist.add_frame(pos=(0.050, 0, -0.0163), quat=quat)
        spec.attach(hand, prefix=f"{side}_hand_", frame=mount)
