class AuraError(Exception):
    """Base exception for AURA."""


class ConfigurationError(AuraError, ValueError):
    """Raised when required provider configuration is missing."""


class LLMInvocationError(AuraError, RuntimeError):
    """Raised when an LLM/provider call fails."""


class ValidationError(AuraError, ValueError):
    """Raised when framework validation fails."""


class KGCompileError(ValidationError):
    """Raised when KG compilation validation fails."""
