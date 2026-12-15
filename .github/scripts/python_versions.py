#!/usr/bin/env python3
"""Compute the window of Python versions CI should test.

The window is every CPython minor release that is

* released and not past its end-of-life date (per https://endoflife.date),
* installable by ``actions/setup-python`` (per actions/python-versions), and
* allowed by ``python_requires`` in setup.cfg.

so CI follows the upstream support window instead of a hard-coded list that
breaks when runners drop an end-of-life interpreter (see issue #132).

When run under GitHub Actions the results are written to ``$GITHUB_OUTPUT``
as ``matrix`` (a JSON list), ``oldest`` and ``newest``. A ``::warning::`` is
emitted when the declared minimum in setup.cfg has reached end-of-life, as a
reminder to raise ``python_requires``.

Usage: python_versions.py [path/to/setup.cfg] [--today YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import configparser
import datetime as dt
import json
import operator
import os
import re
import sys
import time
import urllib.request

EOL_URL = "https://endoflife.date/api/python.json"
MANIFEST_URL = (
    "https://raw.githubusercontent.com/actions/python-versions/main/"
    "versions-manifest.json"
)

Version = tuple[int, int]

_OPS = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}


def parse_version(text: str) -> Version:
    major, minor = text.strip().split(".")[:2]
    return int(major), int(minor)


def fmt(v: Version) -> str:
    return f"{v[0]}.{v[1]}"


def parse_requires(spec: str) -> list[tuple[str, Version]]:
    """Parse a python_requires string such as ``>=3.11, <4`` into clauses.

    Only minor-version granularity matters for choosing interpreters, so patch
    components are dropped. ``<4`` is treated as ``<4.0``.
    """
    clauses = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(>=|<=|==|!=|>|<)\s*(\d+)(?:\.(\d+))?(?:\.\d+)*", part)
        if not m:
            raise ValueError(f"unsupported python_requires clause: {part!r}")
        op, major, minor = m.groups()
        clauses.append((op, (int(major), int(minor or 0))))
    return clauses


def satisfies(v: Version, clauses: list[tuple[str, Version]]) -> bool:
    return all(_OPS[op](v, bound) for op, bound in clauses)


def read_requires(setup_cfg: str) -> str:
    cfg = configparser.ConfigParser()
    if not cfg.read(setup_cfg):
        raise FileNotFoundError(setup_cfg)
    return cfg["options"]["python_requires"]


def fetch_json(url: str, attempts: int = 3):
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nuspacesim-ci"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except OSError as exc:
            if i == attempts - 1:
                raise RuntimeError(f"could not fetch {url}: {exc}") from exc
            time.sleep(2**i)


def supported_cycles(eol_data, today: dt.date) -> list[Version]:
    """Minor releases that are out (released) and not yet end-of-life."""
    out = []
    for row in eol_data:
        try:
            v = parse_version(row["cycle"])
        except ValueError:
            continue
        if v[0] != 3:
            continue
        released = row.get("releaseDate")
        if released and dt.date.fromisoformat(released) > today:
            continue
        eol = row.get("eol")
        # endoflife.date gives either a date string or a boolean.
        if eol is True or (
            isinstance(eol, str) and dt.date.fromisoformat(eol) <= today
        ):
            continue
        out.append(v)
    return sorted(out)


def available_cycles(manifest) -> set[Version]:
    """Minor releases with at least one stable build in setup-python."""
    return {parse_version(r["version"]) for r in manifest if r.get("stable")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("setup_cfg", nargs="?", default="setup.cfg")
    ap.add_argument("--today", type=dt.date.fromisoformat, default=dt.date.today())
    args = ap.parse_args(argv)

    requires = read_requires(args.setup_cfg)
    clauses = parse_requires(requires)

    supported = supported_cycles(fetch_json(EOL_URL), args.today)
    available = available_cycles(fetch_json(MANIFEST_URL))

    window = []
    for v in supported:
        if not satisfies(v, clauses):
            continue
        if v not in available:
            print(
                f"::warning title=Python {fmt(v)} not yet in setup-python::"
                f"Python {fmt(v)} is supported upstream but actions/setup-python "
                "has no stable build yet; skipping it."
            )
            continue
        window.append(v)

    if not window:
        print(
            f"::error::No supported Python version satisfies "
            f"python_requires = {requires!r}."
        )
        return 1

    # Warn when setup.cfg still admits an end-of-life minor release.
    minimums = [b for op, b in clauses if op in (">=", ">")]
    if minimums and supported:
        declared_min = max(minimums)
        if declared_min < supported[0]:
            print(
                f"::warning title=python_requires admits end-of-life Python::"
                f"setup.cfg declares python_requires = {requires!r}, but Python "
                f"{fmt(declared_min)} is end-of-life. The oldest supported release "
                f"is {fmt(supported[0])}; consider raising python_requires."
            )

    matrix = [fmt(v) for v in window]
    result = {"matrix": json.dumps(matrix), "oldest": matrix[0], "newest": matrix[-1]}
    for key, value in result.items():
        print(f"{key}={value}")

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a") as f:
            for key, value in result.items():
                f.write(f"{key}={value}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
