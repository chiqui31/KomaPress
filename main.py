"""KomaPress: local manga translation tool. Run `python main.py` to open the app."""

import logging
import sys

from komapress.gui.window import run_gui

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")  # terminal copy of the logs
    sys.exit(run_gui())
