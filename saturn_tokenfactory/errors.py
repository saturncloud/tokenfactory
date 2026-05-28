class TokenFactoryError(Exception):
    """Base for all shim errors."""


class ConfigError(TokenFactoryError):
    """Missing env var, missing axolotl config file, or invalid YAML."""


class TrainingError(TokenFactoryError):
    """Axolotl exited non-zero, or exited zero without producing expected outputs."""


class RegistrationError(TokenFactoryError):
    """Artifact callback to Atlas failed unrecoverably."""
