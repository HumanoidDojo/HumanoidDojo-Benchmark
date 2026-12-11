"""Independent native Wuji104 suite entry; Main evaluate.py remains separate."""
import importlib.util
from pathlib import Path
import sys
folder=Path(__file__).resolve().parents[1]/'runtime/suites'/('gripper' if sys.argv[1:2]==['gripper'] else 'dex_tac')
if sys.argv[1:2]==['gripper']:del sys.argv[1]
sys.path.insert(0,str(folder))
spec=importlib.util.spec_from_file_location('_explicit_suite_entry',folder/'evaluate.py')
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
main=entry.main
if __name__=='__main__':raise SystemExit(main())
