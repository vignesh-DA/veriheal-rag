"""Event loop setup for Phase 5 command-line processes."""

import asyncio
import sys


def configure_event_loop():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
