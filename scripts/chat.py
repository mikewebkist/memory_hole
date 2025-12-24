#!/usr/bin/env python3
"""Entry point for Memory Hole chat TUI."""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from memory_hole.tui.app import run

if __name__ == "__main__":
    run()
