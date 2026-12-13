"""Pack the 42 paths and occupied cells in a standalone local viewer."""
import base64
import json
import numpy as np
from plan import ANGLES
from render import HERE, cases, label, load, COLORS, TITLES


def encode(array):
    return base64.b64encode(array.tobytes()).decode()


def pack(name):
    g, boxes, data = load(name)
    for d in data:
        trace = d.pop('poses').copy()
        trace[:,3] = np.arctan2(np.sin(trace[:,3]),np.cos(trace[:,3]))
        samples = np.rint(trace*[10,1000,1000,10000])
        assert abs(samples).max() < 32768
        d['trace'] = encode(samples.astype('<i2'))
    return dict(name=name,title=label(name),data=data,boxes=[b.vertices.tolist() for b in boxes],
                grid=[g.width,g.height,g.resolution,g.origin_x,g.origin_y],
                cells=encode(np.packbits(g.data>0,bitorder='little')))


if __name__=='__main__':
    params = dict(trials=[pack(n) for n in cases()],angles=ANGLES,colors=COLORS,titles=TITLES)
    template = (HERE/'viewer.template.html').read_text()
    (HERE/'viewer.html').write_text(template.replace('/*PARAMS*/',json.dumps(params,separators=(',',':'),allow_nan=False)))
