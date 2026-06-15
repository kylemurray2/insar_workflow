"""
insar_workflow — generalized InSAR time-series processing library.

Supports three processing pathways:
  1. CSLC / Dolphin + MintPy   (OPERA L2 CSLCs, phase-linking)
  2. SLC / ISCE2               (raw Sentinel-1 bursts, traditional stack)
  3. OPERA DISP (L3)           (finished displacement stacks, fast analysis)

Usage
-----
Install once:
    pip install -e ~/Software/insar_workflow

Then from any project directory containing a config.yaml:
    from insar_workflow.utils.project_config import load_project_config, get_active_project_root
    from insar_workflow.workflows.cslc_dolphin.setup_dolphin import setup_dolphin_config
"""

__version__ = "0.1.0"
