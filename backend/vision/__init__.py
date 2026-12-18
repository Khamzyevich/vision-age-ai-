"""Local-only Vision Age AI package."""
import os

# Upstream vision libraries must not send analytics or check for updates.
# Explicit asset installers still use their documented download endpoints.
os.environ["YOLO_OFFLINE"] = "true"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
