#!/usr/bin/env python3
# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
"""The parts of NVIDIA's CUDA toolkit that a build WITH_CUDA=ON needs (compiler, runtime library, headers), without its installer or a driver.

  fetch_cuda_toolkit.py VERSION FOLDER       (Linux x64 or Windows x64; VERSION as 12.8.1)

They are NVIDIA's redistributable archives, checked against the SHA-256 values of the manifest of that version. FOLDER must not exist.
"""
import hashlib
import io
import json
import os
import pathlib
import shutil
import sys
import tarfile
import urllib.request
import zipfile

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
# (CUDA 13 has moved parts of cuda_nvcc and cuda_cccl to archives of their own)
PARTS = ("cuda_nvcc", "cuda_crt", "libnvvm", "cuda_cudart", "cuda_cccl", "cccl")


def fetch(path):
    with urllib.request.urlopen(BASE + path, timeout=300) as answer:
        return answer.read()


def main(version, folder):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True)
    platform = "windows-x86_64" if os.name == "nt" else "linux-x86_64"
    manifest = json.loads(fetch(f"redistrib_{version}.json"))
    for part in PARTS:
        if part not in manifest:
            continue
        archive = manifest[part][platform]
        data = fetch(archive["relative_path"])
        if hashlib.sha256(data).hexdigest() != archive["sha256"]:
            sys.exit(f"{archive['relative_path']}: wrong SHA-256")
        unpacked = folder / "unpacked"
        if archive["relative_path"].endswith(".zip"):
            zipfile.ZipFile(io.BytesIO(data)).extractall(unpacked)
        else:
            tarfile.open(fileobj=io.BytesIO(data)).extractall(unpacked, filter="data")
        shutil.copytree(next(unpacked.iterdir()), folder, symlinks=True, dirs_exist_ok=True)
        shutil.rmtree(unpacked)
        print(part, manifest[part]["version"])
    if os.name != "nt" and not (folder / "lib64").exists():
        (folder / "lib64").symlink_to("lib")  # (the name nvcc.profile has for it)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
