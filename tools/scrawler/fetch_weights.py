"""Download the writer and site weights of one revision into the folder of the downloader manifest."""

from pathlib import Path
import runpy
import sys

from huggingface_hub import snapshot_download


def main(downloader: Path, revision: str) -> None:
    manifest = runpy.run_path(str(downloader))
    # A file already at this revision is kept; one from another revision is downloaded again.
    snapshot_download(manifest["REPO"], revision=revision, allow_patterns=manifest["WRITER"] + manifest["SITE"],
                      local_dir=str(downloader.parent))
    print("weights of revision", revision, "are in", downloader.parent)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
