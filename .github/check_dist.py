"""Reject incomplete releases or mismatched precompiled packages before upload."""

import os
import tomllib
from pathlib import Path
from zipfile import ZipFile

from packaging.utils import parse_wheel_filename

PLATFORMS = {
    "win_amd64": True,
    "manylinux_2_28_x86_64": True,
    "manylinux_2_28_aarch64": False,
    "macosx_arm64": False,
    "macosx_x86_64": False,
}


def check_dist(directory: Path, version: str) -> None:
    """Verify that each supported interpreter has one wheel per platform."""
    if os.getenv("EXPECTED_VERSION") and os.environ["EXPECTED_VERSION"] != version:
        raise ValueError("Requested version differs from pyproject.toml")
    if os.getenv("RELEASE_TAG") and os.environ["RELEASE_TAG"] != f"v{version}":
        raise ValueError("Release tag differs from pyproject.toml")
    expected = {
        (f"cp3{minor}", platform) for minor in range(9, 16) for platform in PLATFORMS
    }
    sdist = directory / f"julietta-{version}.tar.gz"
    if not sdist.is_file():
        raise ValueError(f"Missing {sdist.name}")
    for path in sorted(directory.iterdir()):
        if path == sdist:
            continue
        name, release, _, tags = parse_wheel_filename(path.name)
        if name != "julietta" or str(release) != version:
            raise ValueError(f"Unexpected distribution {path}")
        matches = set()
        for tag in tags:
            platform = tag.platform
            if platform.startswith("macosx_"):
                platform = "macosx_" + platform.split("_", 3)[3]
            if tag.interpreter == tag.abi and platform in PLATFORMS:
                matches.add((tag.interpreter, platform))
        if len(matches) != 1 or not matches <= expected:
            raise ValueError(f"Unexpected or duplicate wheel {path}")
        expected -= matches
        _, platform = matches.pop()
        with ZipFile(path) as wheel:
            native = [
                file
                for file in wheel.namelist()
                if file.startswith("julietta/_core.") and file.endswith((".so", ".pyd"))
            ]
            if len(native) != 1 or wheel.testzip() is not None:
                raise ValueError(f"Invalid native wheel {path}")
            if ("julietta/LICENSE-CUDA.txt" in wheel.namelist()) != PLATFORMS[platform]:
                raise ValueError(f"Incorrect CUDA license contents in {path}")
    if expected:
        raise ValueError(f"Missing wheels: {sorted(expected)}")


if __name__ == "__main__":
    with open("pyproject.toml", "rb") as config:
        check_dist(Path("dist"), tomllib.load(config)["project"]["version"])
