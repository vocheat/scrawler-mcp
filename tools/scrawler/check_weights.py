"""Print missing or empty writer and site weights from the downloader manifest."""

from pathlib import Path
import runpy
import sys


def main(downloader: Path) -> None:
    manifest = runpy.run_path(str(downloader))
    for name in manifest["WRITER"] + manifest["SITE"]:
        path = downloader.parent / name
        if not path.is_file() or path.stat().st_size == 0:
            print(path)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
