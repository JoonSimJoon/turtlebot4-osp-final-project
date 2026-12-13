"""Independent checks of the shipped traces, including the exterior loop winding."""
import csv
import json
import math

import numpy as np

from measure import HERE, PREVIOUS, SITES, check, cases, held_faces, measures, score
from plan import RecordedWorld, LIMITS
from render import load


def verify():
    baseline = {r['name']:r for r in csv.DictReader((PREVIOUS/'comparison.csv').read_text().splitlines())}
    rows = list(csv.DictReader((HERE/'comparison.csv').read_text().splitlines()))
    assert len(rows)==42
    for name, coords in cases().items():
        grid, boxes, paths = load(name)
        check(coords,PREVIOUS/name)
        tags=json.loads((PREVIOUS/name/'world/markers.json').read_text())
        for path in paths:
            trace, row = path['poses'], path['row']
            mode = row['mode']
            saved, = [r for r in rows if r['name']==name and r['mode']==mode]
            assert all(saved[k] == ('' if v is None else str(v)) for k,v in row.items())
            assert np.allclose(np.diff(trace[:,0]),.1,atol=.0001)
            assert measures(trace) == (row['metres'],row['turn_deg'])
            scores=score(grid,trace,tags,SITES,native=True)
            for k in ('west','east'):
                assert scores[k]['at_3']==row[k]
            for key,item in scores['markers'].items():
                assert item['samples']==row['samples_'+key]
            for j,box in enumerate(boxes,1):
                assert held_faces(grid,trace,box)==row['geometry_faces'+str(j)]==row['faces'+str(j)]
            if mode=='C':
                for k in ('end_sec','west','east','faces1','faces2','extra','missed'):
                    assert float(baseline[name][k])==row[k]
                continue
            assert np.allclose(trace[0],0.) and trace[-1,0]==row['end_sec']
            assert row['faces1']==row['faces2']==4
            world=RecordedWorld(grid,(0.,0.,0.))
            assert all(world.clear(x,y) for x,y in trace[:,1:3])
            assert np.linalg.norm(np.diff(trace[:,1:3],axis=0),axis=1).max() <= .1*LIMITS['max_velocity'][0]+1e-6
            assert np.abs(np.diff(trace[:,3])).max() <= .1*LIMITS['max_velocity'][2]+1e-6
            if mode=='A':
                a,b = [v['index'] for v in path['events'] if v['kind']=='lap']
                assert math.isclose(trace[b,0],row['lap_sec'])
                assert np.allclose(trace[a,1:3],trace[b,1:3])
                assert min(e['index'] for e in path['events'] if e['mask'])>b
                x,y=trace[a:b+1,1:3].T
                angle=np.unwrap(np.arctan2(y-4.,x+3.))
                assert math.isclose(angle[-1]-angle[0],2*math.pi)
    print('All 42 traces verified, including 14 right-hand loops.')


if __name__=='__main__':
    verify()
