"""Launch one recorded 092909 mission per selected start pose, then analyze and score it."""
import argparse
import csv
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/'scripts'))
from box_only import cases, check, run

LAYOUT = 'random03'
COORDS = cases()[LAYOUT]


def positions():
    with (HERE/'cases.csv').open() as f:
        return {r['name']: ((float(r['x']),float(r['y']),math.radians(float(r['yaw_deg']))),r['label'])
                for r in csv.DictReader(f)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--wall-faces', action='store_true')
    modes.add_argument('--compact-survey', action='store_true')
    parser.add_argument('--duration', type=int)
    parser.add_argument('destination',type=Path)
    parser.add_argument('names',nargs='*')
    args=parser.parse_args()
    starts=positions()
    for name in args.names or starts:
        pose, label = starts[name]
        check(COORDS,start=pose)
        print(name,label,pose,flush=True)
        run(args.destination/name/LAYOUT,COORDS,'slam-tour',True,True,start=pose,
            compact_survey=args.compact_survey,wall_faces=args.wall_faces,
            duration=args.duration if args.duration is not None else (1200 if args.wall_faces else 680))
