"""Interactive MuJoCo layout editor. MuJoCo renders and simulates; Blender persists edits."""
import argparse
from humanoidbench.env import SCENES
from humanoidbench.mouse_view import run

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=SCENES,nargs='?',default='reference_apartment')
    parser.add_argument('--robot',action='store_true')
    parser.add_argument('--task')
    parser.add_argument('--layout',action='store_true',help='Compatibility flag; mouse layout editing is always available')
    parser.add_argument('--smoke-frames',type=int,default=0)
    run(parser.parse_args())
if __name__=='__main__':main()
