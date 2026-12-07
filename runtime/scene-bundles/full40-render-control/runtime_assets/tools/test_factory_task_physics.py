"""Validate current operation-region physics for factory."""
import runpy,sys
from pathlib import Path

def validate_all():
    sys.argv=[str(Path(__file__).with_name("test_operation_regions.py")),"--scene","factory"]
    runpy.run_path(sys.argv[0],run_name="__main__")

if __name__=="__main__":
    validate_all()
