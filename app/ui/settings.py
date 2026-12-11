from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DashboardSettings:
    """Store shared detection settings."""

    confidence: float
    device: str
    image_size: int
