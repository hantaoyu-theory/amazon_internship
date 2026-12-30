"""Keep the historical one-pass pilot separate from the fixed C/R experiment."""

import os

from supervision import substitution as pilot
from supervision import substitution_fixed_sft as matched

FIXED = os.environ.get("FIXED_CR") == "1"
ROOT, folder = (matched.ROOT, matched.folder) if FIXED else (pilot.ROOT, pilot.folder)
