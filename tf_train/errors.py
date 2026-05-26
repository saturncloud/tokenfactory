class TFTrainError(Exception):
    """Base for all training-script errors."""


class ConfigError(TFTrainError):
    """Bad/missing env, or hyperparameter drift on resume."""


class DatasetError(TFTrainError):
    """Dataset missing, empty, malformed, or fails format detection."""


class ModelLoadError(TFTrainError):
    """Base model download or instantiation failed."""


class TrainingError(TFTrainError):
    """SFTTrainer raised during training (OOM, NaN loss, etc.)."""


class RegistrationError(TFTrainError):
    """Artifact callback to Atlas failed unrecoverably."""
