import logging
import sys
import unittest

from config.logging_config import setup_logging


class TestLoggingConfig(unittest.TestCase):
    def test_console_handler_writes_to_stdout(self):
        root = logging.getLogger()
        saved_handlers = list(root.handlers)
        saved_level = root.level
        try:
            root.handlers.clear()
            setup_logging()
            stream_handlers = [
                h
                for h in root.handlers
                if type(h) is logging.StreamHandler
            ]
            self.assertEqual(len(stream_handlers), 1)
            self.assertIs(stream_handlers[0].stream, sys.stdout)
        finally:
            for h in list(root.handlers):
                if h not in saved_handlers:
                    try:
                        h.close()
                    except Exception:
                        pass
            root.handlers[:] = saved_handlers
            root.setLevel(saved_level)


if __name__ == "__main__":
    unittest.main()
