"""AURA framework package.

Keep package import lightweight. Import concrete pipelines from
`aura.pipelines.*` directly to avoid circular imports between optional
providers, pipelines, and strategies.
"""

from aura.core.config import AuraConfig

__all__ = ["AuraConfig"]
