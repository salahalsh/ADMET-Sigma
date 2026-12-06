"""What AOP fields does the engine actually expose, and is any of them
liver-specific? Queried directly rather than assumed from memory of the
simvastatin profile seen earlier.
"""
import json
import os
import sys
from pathlib import Path

WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

# Troglitazone: a real, documented hepatotoxicant (withdrawn for DILI), the
# strongest test of whether a liver-specific AOP signal exists at all.
r = ADMETAggregator().calculate(
    "CC1=C(C2=C(CCC(O2)(C)COC3=CC=C(C=C3)CC4C(=O)NC(=O)S4)C(=C1O)C)C", engine="ML")
aop_keys = sorted(k for k in r if k.startswith("aop"))
print("all aop_* keys:", aop_keys)
for k in aop_keys:
    print(f"  {k}: {r[k]}")
