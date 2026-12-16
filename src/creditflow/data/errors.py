"""Pipeline errors mapped to process exit codes."""


class DataPipelineError(Exception):
    """Base error for the phase 1 data pipeline."""

    exit_code = 1


class DataAccessError(DataPipelineError):
    """A required file is missing, unreadable, or was not downloaded."""

    exit_code = 2


class DataValidationError(DataPipelineError):
    """The table failed a schema or split check."""

    exit_code = 1
