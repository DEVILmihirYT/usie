"""Module entrypoint: python -m usie."""
from .interfaces.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
