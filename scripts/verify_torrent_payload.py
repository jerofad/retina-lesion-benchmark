"""Check a downloaded single-file payload against the SHA-1 piece hashes of its .torrent file.

A .torrent stores the exact length and a SHA-1 hash of every piece of the payload, so any copy of the file
(official server, web seed, mirror) can be proven bit-identical to the published one.

Example:
    python scripts/verify_torrent_payload.py \
        data/raw/DiaRetDB1/817b91fd639263f6f644de4ccc9575c20b005c6c.torrent \
        data/raw/DiaRetDB1/ddb1_v02_01.tar.gz
Exit status 0 if the file matches, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def bdecode(data: bytes, i: int = 0):
    """Minimal bencode decoder: returns (value, next index)."""
    token = data[i : i + 1]
    if token == b"i":
        end = data.index(b"e", i)
        return int(data[i + 1 : end]), end + 1
    if token in (b"l", b"d"):
        i, items = i + 1, []
        while data[i : i + 1] != b"e":
            value, i = bdecode(data, i)
            items.append(value)
        return (dict(zip(items[::2], items[1::2], strict=True)) if token == b"d" else items), i + 1
    colon = data.index(b":", i)
    length = int(data[i:colon])
    return data[colon + 1 : colon + 1 + length], colon + 1 + length


def verify(torrent: Path, payload: Path) -> tuple[bool, str]:
    info = bdecode(torrent.read_bytes())[0][b"info"]
    if b"files" in info:
        return False, "multi-file torrents are not supported"
    length, piece_length, hashes = info[b"length"], info[b"piece length"], info[b"pieces"]
    if not payload.is_file():
        return False, f"{payload} does not exist"
    if payload.stat().st_size != length:
        return False, f"size {payload.stat().st_size} != {length} bytes expected"
    with payload.open("rb") as file:
        for index in range(len(hashes) // 20):
            if hashlib.sha1(file.read(piece_length)).digest() != hashes[20 * index : 20 * index + 20]:
                return False, f"piece {index} hash mismatch"
    pieces, name = len(hashes) // 20, info[b"name"].decode()
    return True, f"{payload.name}: {length} bytes, all {pieces} piece hashes match {name}"


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    ok, message = verify(Path(sys.argv[1]), Path(sys.argv[2]))
    print(("OK " if ok else "FAILED ") + message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
