"""Test isolation: never load the developer's local ``.env`` file during pytest.

Must run before ``copilot.config`` is imported, so it is set at module import time.
"""

import os

os.environ["COPILOT_ENV_FILE"] = ""
