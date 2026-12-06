"""What does real inter-engine consensus look like for one compound?

figS3_consensus_heatmap has no generator script anywhere in the project, and
its 4 columns (Physicochemical, Absorption/Distribution, Metabolism,
Toxicity) don't match consensus_scoring.py's actual domains (physicochemical,
clinical, toxicity -- no 'absorption/distribution' or 'metabolism' exists).
This queries the live MULTI engine once to see what, if anything, is real.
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

r = ADMETAggregator().calculate("CC(=O)OC1=CC=CC=C1C(=O)O", engine="MULTI")  # Aspirin
keep = {k: v for k, v in r.items() if "consensus" in k.lower() or "agreement" in k.lower()
       or "engine" in k.lower() or "disagree" in k.lower()}
print(json.dumps(keep, indent=2, default=str))
print("\nall top-level keys:", len(r))
