"""python -m gridhound [команда ...] — короткий путь к CLI/GUI."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
