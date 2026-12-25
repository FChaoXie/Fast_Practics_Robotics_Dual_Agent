"""Passive fixtures only. No constraints between gripper and loose parts."""
from xml.etree.ElementTree import SubElement as add
import numpy as np


def vec(x):
    return ' '.join(str(float(v)) for v in x)


def box(parent, pos, dims, color, **kwargs):
    return add(parent, "geom", type="box", pos=vec(pos), size=vec(np.array(dims)/2),
               rgba=color+" 1", **kwargs)


GOLD = ".95 .55 .12"
BLUE = ".17 .36 .57"
GREEN = ".04 .34 .21"
BLACK = ".09 .11 .14"


def components(world, task, clearance, rng, jitter):
    # Keep nominal part locations private to the simulator. Positions vary independently.
    loose, target = np.array([[.317, -.053], [.331, .054]])
    for xy in (loose, target):
        xy += rng.uniform(-jitter, jitter, 2)
    fixture = add(world, 'body', name="fixture", pos=vec([*target, 0]))
    part = add(world, 'body', name="part", pos=vec([*loose, .016 if task=="ram" else .023]))
    add(part, 'freejoint')
    g = clearance / 2000
    if task == 'peg':
        add(part, 'geom', type='cylinder', size='.005 .022', mass='.024',
            rgba=GOLD+' 1', condim='4', friction='.6 .0001 .00001')
        # Circumscribed polygon around bore. Facets overlap away from the opening.
        n = 128
        r = .005 + g
        for i in range(n):
            a = i * 2*np.pi/n
            box(fixture, [(r+.009)*np.cos(a),(r+.009)*np.sin(a),.011],
                [.018,.0012,.022], BLUE, euler=vec([0,0,a]))
    elif task == 'lpeg':
        # Cross section = 16 x 12 mm minus the upper right 10 x 6 mm.
        box(part, [-.005,0,0], [.006,.012,.044], GOLD, mass='.014')
        box(part, [.003,-.003,0], [.010,.006,.044], GOLD, mass='.012')
        for x in (-1,1):
            box(fixture, [x*(.014+g),0,.011],[.012,.036,.022],BLUE)
        for y in (-1,1):
            box(fixture, [0,y*(.012+g),.011],[.016+2*g,.012,.022],BLUE)
        box(fixture,[.003+g,.003+g,.011],[.010,.006,.022],BLUE)
    elif task == 'ram':
        # Simplified desktop DIMM, key and socket. Explicit bottom and two compliant end tabs.
        box(fixture,[0,0,.001],[.178,.071,.002],GREEN)
        box(fixture,[0,0,.003],[.146,.009,.002],BLACK)
        for side in (-1,1):
            box(fixture,[0,side*.00245,.0075],[.134,.003,.007],BLACK)
            box(fixture,[side*.0675,0,.011],[.001,.009,.014],BLACK)
            tab = add(fixture,'body',pos=vec([side*.0697,0,.009]))
            add(tab,'joint',axis=vec([0,side,0]),range='0 .65',damping='.0004',
                stiffness='.013',armature='.000003')
            box(tab,[side*.0025,0,.007],[.004,.008,.018],'.78 .82 .86',mass='.003')
            box(tab,[0,0,.016],[.005,.008,.002],'.78 .82 .86',mass='.001')
        box(fixture,[.009,0,.0055],[.0017,.0019,.003],BLACK)
        box(part,[0,0,.002],[.133,.0014,.027],GREEN,mass='.011')
        for a,b in [(-.0665,.0078),(.0102,.0665)]:
            box(part,[(a+b)/2,0,-.0135],[b-a,.0014,.004],GOLD,mass='.001')
        for i in range(8):
            box(part,[(i-3.5)*.015,0,.001],[.011,.0034,.014],BLACK,mass='.001')
        # Two low ledges in a passive feeder hold the loose board upright.
        for side in (-1,1):
            box(world,[* (loose+[0,side*.003]),.003],[.105,.004,.006],BLUE)
    else:
        raise ValueError(task)
