"""Command line entry point: ``python -m sonos_sendspin_bridge``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

from . import __version__
from .app import run
from .config import load_config
from .web import LogBuffer


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Music Assistant Sendspin streams on Sonos speakers.")
    parser.add_argument("--config", default=os.environ.get("CONFIG_FILE", "/config/config.yaml"))
    parser.add_argument("--data", default=os.environ.get("DATA_DIR", ""), help="State folder (default: next to config)")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args()

    config_path = Path(args.config)
    data_dir = Path(args.data) if args.data else config_path.parent
    level = load_config(config_path).log_level.upper()
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    buffer = LogBuffer()
    buffer.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    logging.getLogger().addHandler(buffer)
    for noisy in ("soco", "urllib3", "aiohttp.access"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, logging.getLogger().level))
    logging.getLogger(__name__).info("Sonos Sendspin Bridge %s", __version__)
    try:
        asyncio.run(run(config_path, data_dir))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
