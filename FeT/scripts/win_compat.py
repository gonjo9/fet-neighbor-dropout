"""Windows-only shims so upstream FeT scripts run without algorithm changes."""
import os
import sys
from collections import namedtuple

_UnameResult = namedtuple("uname_result", ("sysname", "nodename", "release", "version", "machine"))


def patch_os_uname():
    if hasattr(os, "uname"):
        return

    def _uname():
        ver = sys.getwindowsversion()
        return _UnameResult(
            "Windows",
            os.environ.get("COMPUTERNAME", "localhost"),
            str(ver.major),
            f"{ver.major}.{ver.minor}.{ver.build}",
            os.environ.get("PROCESSOR_ARCHITECTURE", "AMD64"),
        )

    os.uname = _uname
