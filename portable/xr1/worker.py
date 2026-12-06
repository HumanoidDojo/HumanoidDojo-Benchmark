"""torchrun worker with isolated Python, including for distributed child processes."""
import os
import sys
if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, '-I', '-B', __file__])
sys.path.insert(0, '/repo/portable/xr1')
from entry import main
sys.argv = [__file__, 'worker']
main()
