import math
from xml.etree import ElementTree as ET
import mujoco
import numpy as np
from .kinematics import BASE_Z, _XML
from .scene import BLOCK_TOP, TRAY_WALL_TOP, KIT, bolt_dims, footprint

class SweepGuard:

    def __init__(self, scene, released, source, hulls, grasp=None):
        tree = ET.fromstring(_XML)
        assets = ET.SubElement(tree, 'asset')
        world = tree.find('worldbody')
        mount = world.find(".//body[@name='base_mount']")
        obstacles = []

        def obstacle(name, kind, position, size, yaw=0.0):
            attrs = dict(name=name, type=kind, pos=' '.join(map(str, position)), size=' '.join(map(str, size)), euler=f'0 0 {yaw}')
            ET.SubElement(world, 'geom', attrs)
            obstacles.append(name)
        obstacle('surface', 'plane', (0, 0, -BASE_Z), (2, 2, 0.01))
        fx = scene.fixture
        for name, left, right, height in (('fixture_block', -0.026, 0.125, BLOCK_TOP), ('fixture_tray', -0.125, -0.026, TRAY_WALL_TOP)):
            xy = fx.to_world([(left + right) / 2, 0.0])
            obstacle(name, 'box', (*xy, height / 2 - BASE_Z), ((right - left) / 2, 0.115, height / 2), fx.yaw)
        cylinders = list(released.values())
        for part in scene.parts.values():
            if part.name == source or part.name in released:
                continue
            radius = footprint(part.part_id)
            if part.kind == 'bolt':
                pts = part.bolt_points()
                dims = bolt_dims(part.part_id)
                delta = np.array([0.0, 0.0, BASE_Z])
                head, under, tip = (pts['head'], pts['under'], pts['tip'])
                head_end = 2 * head - under
                for begin, end, radial in ((tip, under, dims['d'] / 2), (under, head_end, dims['af'] / math.sqrt(3))):
                    name = f'loose_bolt{len(obstacles)}'
                    ET.SubElement(world, 'geom', name=name, type='capsule', size=str(radial + 0.002), fromto=' '.join(map(str, np.r_[begin - delta, end - delta])))
                    obstacles.append(name)
                continue
            else:
                height = part.pos[2] + (radius if part.pose == 'on_edge' else KIT[part.part_id]['thickness'] / 2)
            cylinders.append((part.pos[:2], height, radius))
        for i, (xy, height, radius) in enumerate(cylinders):
            height = max(0.002, height)
            obstacle(f'neighbour{i}', 'cylinder', (*xy, height / 2 - BASE_Z), (radius, height / 2))
        self.gaps = np.asarray([h['gap'] for h in hulls])
        for i, (lo, hi) in enumerate(zip(hulls, hulls[1:])):
            vertices = np.vstack((lo['points'], hi['points']))
            name = f'hand_sweep{i}'
            ET.SubElement(assets, 'mesh', name=name, vertex=' '.join(map(str, vertices.ravel())))
            ET.SubElement(mount, 'geom', name=name, type='mesh', mesh=name, pos='0 0 .100', quat='.70710678 0 0 -.70710678')
        carried = []
        if grasp is not None:
            tcp = ET.SubElement(mount, 'body', pos='0 0 .100', quat='.70710678 0 0 -.70710678')
            template = scene.parts[source]
            rotation, centre = (grasp.part_rel_R, grasp.part_rel_p)
            kit = KIT[template.part_id]
            if template.kind == 'bolt':
                dims = bolt_dims(template.part_id)
                axis = rotation[:, 0]
                under = dims['head_x'] - dims['hh'] / 2
                sections = [(dims['tip_x'], under, dims['d'] / 2), (under, under + dims['hh'], dims['af'] / math.sqrt(3))]
            else:
                axis = rotation[:, 2]
                sections = [(-kit['thickness'] / 2, kit['thickness'] / 2, footprint(template.part_id))]
            for index, (a, b, radius) in enumerate(sections):
                name = f'carried{index}'
                ET.SubElement(tcp, 'geom', type='cylinder', name=name, size=str(radius), fromto=' '.join(map(str, np.r_[centre + a * axis, centre + b * axis])))
                carried.append(name)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        geom = lambda name: self.model.geom(name).id
        self.obstacles = [geom(name) for name in obstacles]
        self.hand = [geom(f'hand_sweep{i}') for i in range(len(hulls) - 1)]
        self.carried = [geom(name) for name in carried]
        self.arm = [geom(n) for n in ('forearm_collision', 'wrist_1_collision', 'wrist_2_collision', 'wrist_3_collision', 'wrist_mount_puck_collision', 'wrist_mount_tube_collision', 'wrist_mount_plate_collision')]

    def clear(self, kin, initial, path, gaps):
        low, high = sorted(gaps)
        indices = np.clip(np.searchsorted(self.gaps, [low, high]) - 1, 0, len(self.hand) - 1)
        hand = self.hand[indices[0]:indices[1] + 1]
        geoms = hand + self.arm + self.carried
        model, data = (self.model, self.data)

        def separated(q, motion):
            if kin.box_margin(q, 0.25) < motion:
                return False
            data.qpos[:6] = q
            mujoco.mj_kinematics(model, data)

            def enough(a, b, limit):
                cutoff = limit + 1e-05
                return mujoco.mj_geomDistance(model, data, a, b, cutoff, None) >= limit
            for g in geoms:
                for i, o in enumerate(self.obstacles):
                    if not enough(g, o, (0.005 if i == 0 else 0.012) + motion):
                        return False
            return all((enough(g, self.arm[0], 0.012 + 2 * motion) for g in hand + self.arm[2:]))

        def interval(a, b):
            delta = abs(b - a)
            radius = 0.5 * float(delta @ (1.85, 1.85, 1.2, 0.61, 0.5, 0.38))
            mid = 0.5 * (a + b)
            if separated(mid, radius):
                return True
            if radius < 0.0002 or not separated(mid, 0.0):
                return False
            return interval(a, mid) and interval(mid, b)
        previous = initial
        for target in path:
            if not interval(previous, target):
                return False
            previous = target
        return True
