"""Copy the group's outputs to results/<GROUP>/ and results/consolidated/. Usage: python src/s12_layout.py [GROUP_CODE]"""
import shutil, sys
from common import RES

GROUP = sys.argv[1] if len(sys.argv) > 1 else "B03-XX"   # TODO: replace XX with the real group code
for dest in (RES / GROUP, RES / "consolidated"):
    dest.mkdir(exist_ok=True)
    for f in RES.iterdir():
        if f.is_file() and f.suffix in (".csv", ".json"):
            shutil.copy2(f, dest / f.name)
