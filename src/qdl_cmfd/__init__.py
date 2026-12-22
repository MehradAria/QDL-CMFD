"""QDL-CMFD: Quality-independent and Deep Learning-based Copy-Move Forgery Detection.

Reference:
    Aria M, Hashemzadeh M, Farajzadeh N.
    "QDL-CMFD: a Quality-independent and Deep Learning-based Copy-Move image
    Forgery Detection method". Neurocomputing. 2022; 511:213-236.
    DOI: 10.1016/j.neucom.2022.09.017
"""

from qdl_cmfd.config import (
    BrisqueConfig,
    CmfdConfig,
    OsrganConfig,
    PipelineConfig,
    TrainingConfig,
    get_repo_root,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "BrisqueConfig",
    "CmfdConfig",
    "OsrganConfig",
    "PipelineConfig",
    "TrainingConfig",
    "get_repo_root",
]
