"""Optional, read-only Critic recommendations. No execution policy lives here."""
from .ranking import select
from .projection import project

__all__ = ["select", "project"]
