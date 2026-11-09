"""assay — data profiling and drift detection with no runtime surprises.

Typical use::

    import pandas as pd
    from assay import profile_frame, compare_frames

    frame = pd.read_csv("data.csv")
    profile = profile_frame(frame, name="data")
    profile.to_html("profile.html")
    profile.to_json("profile.json")

    report = compare_frames(old_frame, new_frame)
    print(report.overall)
"""

from __future__ import annotations

from .drift import (
    ColumnDrift,
    DriftReport,
    SchemaDiff,
    compare_frames,
    describe_drift,
)
from .io import detect_format, load_frame
from .profile import (
    ColumnProfile,
    DatasetInfo,
    Profile,
    QualityReport,
    describe_profile,
    profile_frame,
)
from .types import ColumnKind, infer_kind
from .version import __version__

__all__ = [
    "ColumnDrift",
    "ColumnKind",
    "ColumnProfile",
    "DatasetInfo",
    "DriftReport",
    "Profile",
    "QualityReport",
    "SchemaDiff",
    "__version__",
    "compare_frames",
    "describe_drift",
    "describe_profile",
    "detect_format",
    "infer_kind",
    "load_frame",
    "profile_frame",
]
