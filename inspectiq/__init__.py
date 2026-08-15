"""InspectIQ core package."""

from inspectiq.detector import StatisticalAnomalyDetector
from inspectiq.types import InspectionResult

__all__ = ["InspectionResult", "StatisticalAnomalyDetector"]
