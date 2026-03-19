# type: ignore
"""
VSAR – Hybrid PS+DS processing module.

Implements SQueeSAR-style hybrid processing:
  1. Detect Distributed Scatterer (DS) pixels via SHP analysis
  2. Optimise DS phase through phase linking (EMI / MLE / PTA / adaptive)
  3. Augment existing PS pscands files with DS candidates
  4. flow.py steps 1-8 then process the combined PS+DS set transparently

Entry point: VSARStep
"""

from modules.python.s1.vsar.vsar_step import VSARStep

__all__ = ["VSARStep"]
