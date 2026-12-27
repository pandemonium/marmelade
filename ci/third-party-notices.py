#!/usr/bin/env python3
"""Print the licences of everything compiled into `lady`, for the release archive.

Usage: ci/third-party-notices.py <target-triple>

Reads the licence files out of the crates themselves. A crate without one is an error,
rather than a gap nobody notices.
"""

import json
import subprocess
import sys
from pathlib import Path

RULE = "=" * 80

# Not a Cargo dependency: `src/hash.rs` says where it comes from.
COPIED = [("rustc-hash 1.1.0", "MIT", "Copyright 2015 The Rust Project Developers")]

# Linked into every Rust program, and not in the dependency tree either.
IMPLICIT = [
    ("The Rust standard library", "MIT OR Apache-2.0", "Copyright (c) The Rust Project Contributors")
]


def cargo(*arguments):
    return subprocess.run(
        ["cargo", *arguments, "--locked"], check=True, stdout=subprocess.PIPE, text=True
    ).stdout


def mit(holder):
    """The MIT licence as this repository has it, for another copyright holder."""
    text = Path(__file__).resolve().parent.parent.joinpath("LICENSE").read_text()
    title, _, permission = text.split("\n\n", 2)
    return f"{title}\n\n{holder}\n\n{permission}"


def licence_files(directory, licence):
    """Under a choice that includes MIT the MIT text is enough; otherwise, all of them."""
    names = ("licen", "copying", "copyright", "notice", "unlicense")
    files = sorted(f for f in directory.iterdir() if f.is_file() and f.name.lower().startswith(names))
    choice = [f for f in files if "mit" in f.name.lower() and " AND " not in licence]
    return choice or files


def main(target):
    linked = {
        tuple(line.split()[:2])
        for line in cargo(
            "tree", "-p", "marmelade", "-e", "normal", "--target", target, "--prefix", "none"
        ).splitlines()
        if line
    }
    packages = [
        package
        for package in json.loads(cargo("metadata", "--format-version", "1"))["packages"]
        if package["source"] and (package["name"], f"v{package['version']}") in linked
    ]

    notices = [(name, licence, mit(holder)) for name, licence, holder in COPIED + IMPLICIT]
    missing = []
    for package in packages:
        name = f"{package['name']} {package['version']}"
        files = licence_files(Path(package["manifest_path"]).parent, package["license"])
        if files:
            text = "\n\n".join(f.read_text() for f in files)
            notices.append((name, package["license"], text))
        else:
            missing.append(name)

    if missing:
        sys.exit("no licence file in: " + ", ".join(missing))

    print("`lady` contains the following, each under its own licence.")
    for name, licence, text in notices:
        print(f"\n{RULE}\n{name} -- {licence}\n{RULE}\n\n{text.strip()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
