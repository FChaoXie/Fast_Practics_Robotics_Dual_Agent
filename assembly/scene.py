"""Private MuJoCo scene. Parameters and part placement never cross the sensor API."""
from xml.etree import ElementTree as et
from xml.etree.ElementTree import SubElement as add
import numpy as np
import mujoco as mj
from .piper import URDF, ASSETS, origin, transform
from .fixtures import box, components, vec


def placement(t):
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, np.ascontiguousarray(t[:3, :3]).reshape(-1))
    return dict(pos=vec(t[:3,3]), quat=vec(quat))


def arm(world, act, name, spec, ctrl):
    prefix = name + '_'
    bodies = {'base_link': add(world,'body', name=prefix+'base_link',
                               **placement(transform(spec['operator_T_base'])))}
    for j in URDF.findall('joint'):
        link = j.find('child').get('link')
        if link == 'base_link':
            continue
        b = add(bodies[j.find('parent').get('link')], 'body', name=prefix+link, **placement(origin(j)))
        bodies[link] = b
        if j.get('type') == 'fixed':
            continue
        joint = prefix + j.get('name')
        limit = j.find('limit')
        i = int(link[-1])-1
        jaw = i >= 6
        add(b,'joint', name=joint, axis=j.find('axis').get('xyz'),type='slide' if jaw else 'hinge',
            range=limit.get('lower')+' '+limit.get('upper'), damping='1' if jaw else '.12',
            armature='.005' if jaw else '.012')
        torque = ctrl['gripper_force'] if jaw else ctrl['torque'][i]
        add(act,'position',name=joint,joint=joint,forcelimited='true',forcerange=vec([-torque,torque]),
            kp='5500' if jaw else str(ctrl['kp'][i]),kv='22' if jaw else str(ctrl['kd'][i]))
    for link,b in bodies.items():
        inertial = URDF.find(f"link[@name='{link}']/inertial")
        tensor = inertial.find('inertia')
        add(b,'inertial',pos=inertial.find('origin').get('xyz'),mass=inertial.find('mass').get('value'),
            fullinertia=' '.join(tensor.get('i'+ij) for ij in ('xx','yy','zz','xy','xz','yz')))
        color = '.82 .85 .88 1' if link in ('link2','link3','link5') else '.16 .2 .25 1'
        add(b,'geom',type="mesh",mesh=link,rgba=color,friction="1 .0003 .00002",condim="4")
    hand = bodies['gripper_base']
    add(hand,'site',name=prefix+'tcp',size='.001',rgba='0 0 0 0',**placement(transform(spec['flange_T_tcp'])))
    return hand


def build(cfg, task, seed, jitter):
    root = et.Element("mujoco")
    add(root,"compiler",angle="radian",autolimits="true",balanceinertia="true",inertiafromgeom="auto")
    add(root,"option",timestep=str(cfg['dt']),integrator='implicitfast',iterations='80',
        tolerance='1e-10',cone='elliptic',impratio='10',gravity='0 0 -9.81')
    add(add(root,'default'),'geom',solref='.001 1',solimp='.98 .999 .000035',friction='.52 .0001 .00001')
    sizes = [p["size"] for p in cfg["profiles"].values()]
    visual = add(root,'visual')
    add(visual,'global',offwidth=str(max(s[0] for s in sizes)),offheight=str(max(s[1] for s in sizes)))
    add(visual,'quality',offsamples='2')
    add(visual,'map',znear='.005',zfar='20')
    add(visual,'headlight',ambient='.42 .42 .42',diffuse='.45 .45 .45',specular='.1 .1 .1')
    asset = add(root,'asset')
    for f in sorted(ASSETS.glob('*.STL')):
        add(asset,'mesh',name=f.stem,file=str(f))
    world = add(root,'worldbody')
    add(world,'light',pos='.3 -.25 1.25',dir='0 .18 -1',diffuse='.6 .6 .6',ambient='.12 .12 .12',directional='true')
    box(world,[0,0,-.86],[6,6,.04],'.2 .25 .3')
    for x in (-.11,.91):
        for y in (-.39,.39):
            box(world,[x,y,-.445],[.05,.05,.79],'.25 .32 .4')
    box(world,[.40,0,-.025],[1.16,.88,.05],'.48 .53 .55')
    act = add(root,'actuator')
    hands = {n:arm(world,act,n,s,cfg["motion"]) for n,s in cfg["arms"].items()}
    for n,s in cfg['cameras'].items():
        profile = cfg['profiles'][s['device']]
        parent = s['parent']
        if parent:
            t = transform(cfg['arms'][parent]['flange_T_tcp']) @ transform(s['tcp_T_camera'])
            mount = add(hands[parent],'body',name=n+'_housing',**placement(t))
            box(mount,[0,0,-.012],np.array(profile["body_mm"])/1000,'.12 .14 .17',mass='.068')
            box(hands[parent],[.057,0,.032],[.056,.016,.007],'.2 .22 .25',mass='.015')
        else:
            mount = add(world,'body',name=n+'_housing',**placement(transform(s['operator_T_camera'])))
            box(mount,[0,0,-.014],np.array(profile["body_mm"])/1000,'.08 .1 .14')
        # OpenCV +Z forward, +Y down. Camera and housing move only through their parent.
        add(mount,'camera',name=n,mode='fixed',quat='0 1 0 0',fovy=str(s['render_fovy']))
    contact = add(root, 'contact')
    for arm_id in hands:
        # First joint is seated inside its own fixed base (convex hull overlap).
        add(contact,'exclude',body1=arm_id+'_base_link',body2=arm_id+'_link1')
    if task is not None:  # Robot-only path checker excludes all task geometry.
        components(world,task,cfg['diametral_clearance_mm'],np.random.default_rng(seed),jitter)
    return mj.MjModel.from_xml_string(et.tostring(root,encoding='unicode'))
