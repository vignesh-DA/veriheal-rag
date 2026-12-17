import asyncio
import sys

from veriheal.phase5_cli import configure_event_loop


def test_phase5_cli_event_loop():
    original = asyncio.get_event_loop_policy()
    try:
        configure_event_loop()
        if sys.platform == "win32":
            loop = asyncio.new_event_loop()
            try:
                assert isinstance(loop, asyncio.SelectorEventLoop)
            finally:
                loop.close()
        else:
            assert asyncio.get_event_loop_policy() is original
    finally:
        asyncio.set_event_loop_policy(original)
