"""Stop and restart exceptions shared by the run loops.

A RunStop means a locked check failed. Finished rows already on disk are
kept, and the entry script records the stop and exits nonzero. Each stage
has its own subclass so a message can be traced to the stage that raised it.
RestartChunk is not a failure: it ends a long process after a chunk of
forwards so a shell loop can restart it (exit code 75).
"""


class RunStop(RuntimeError):
    """Base class for every locked-check failure in the study."""


class PilotStop(RunStop):
    """Edit accounting or the fraction-0 check failed (pilot rules)."""


class RetentionStop(RunStop):
    """A stratified-retention edit or placement check failed."""


class CrossDetectorStop(RunStop):
    """A PV-RCNN cross-detector lock failed."""


class PerClassStop(RunStop):
    """A Pedestrian or Cyclist lock failed."""


class AblationStop(RunStop):
    """An ablation lock failed."""


class GalleryStop(RunStop):
    """A gallery selection, forward, or report lock failed."""


class RestartChunk(Exception):
    """Enough new forwards for this process. Every CSV is flushed."""
