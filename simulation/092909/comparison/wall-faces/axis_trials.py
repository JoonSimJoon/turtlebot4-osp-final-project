"""Two additional runs for checking the survey axis independently of closure."""
import argparse
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'start-obstacles'))
from trials import COORDS, LAYOUT, positions, run

CASES = {'aisle': positions()['aisle'], 'north': ((-6.5,12.5,math.pi/2), '북쪽 짧은 벽')}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('cases',nargs='*')
    args = parser.parse_args()
    for name in args.cases or CASES:
        run(args.destination/name/LAYOUT,COORDS,'slam-tour',True,True,start=CASES[name][0],
            wall_faces=True,duration=1200)
