"""
AlloFlow: Dual-mode computational framework for allosteric and cryptic pocket discovery.

AlloFlow combines ensemble generation with machine learning to predict allosteric sites
through two complementary approaches:
- AlloFlow-Lite: Fast screening using Normal Mode Analysis (NMA) 
- AlloFlow-Full: High-accuracy predictions using flow-matched conformational sampling
"""

from .__version__ import __version__

__all__ = ["__version__"]