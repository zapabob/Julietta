"""Install just the CUDA compiler, headers and runtime for x86-64 wheel jobs."""

import hashlib
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

# SHA-256 from NVIDIA's compute/cuda/redist/redistrib_12.9.1.json.
BASE = "https://developer.download.nvidia.com/compute/cuda/redist"
ARCHIVES = {
    "cuda_nvcc": (
        "12.9.86",
        "7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35",
        "227b109663b5e57d2718bcabb24a4ba0d9d4e52d958e327dc476f7c28691be85",
    ),
    "cuda_cccl": (
        "12.9.27",
        "8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa",
        "17aaa7c6b8f94a417d8f3261780b7e34b9cbdfab7513bce86768623b06aa28b5",
    ),
    "cuda_cudart": (
        "12.9.79",
        "1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99",
        "179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8",
    ),
}


def install(prefix: Path) -> None:
    """Verify each archive before extracting it into a fresh CI directory."""
    windows = sys.platform == "win32"
    platform = "windows-x86_64" if windows else "linux-x86_64"
    extension = ".zip" if windows else ".tar.xz"
    prefix.mkdir(parents=True)
    for name, (version, linux_hash, win_hash) in ARCHIVES.items():
        stem = f"{name}-{platform}-{version}-archive"
        url = f"{BASE}/{name}/{platform}/{stem}{extension}"
        logging.info("Downloading %s", url)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / (stem + extension)
            with urlopen(url, timeout=90) as response, archive.open("wb") as file:
                shutil.copyfileobj(response, file)
            with archive.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest != (win_hash if windows else linux_hash):
                raise ValueError(f"Incorrect SHA-256 for {stem}")
            if windows:
                shutil.unpack_archive(archive, tmp)
            else:
                shutil.unpack_archive(archive, tmp, filter="data")
            shutil.copytree(Path(tmp) / stem, prefix, symlinks=True, dirs_exist_ok=True)
    if not windows and not (prefix / "lib64").exists():
        (prefix / "lib64").symlink_to("lib", target_is_directory=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    install(Path(sys.argv[1]))
