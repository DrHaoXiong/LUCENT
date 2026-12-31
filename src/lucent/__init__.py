"""Locus-traceable spatial cell–cell communication evidence."""
__version__ = "0.2.1"
from .spatial import SpatialData, aggregate_complex_counts, prepare_hypothesis, test_hypothesis
from .calibration import CountCalibrationConfig
__all__ = ["SpatialData", "aggregate_complex_counts", "prepare_hypothesis", "test_hypothesis", "CountCalibrationConfig"]
