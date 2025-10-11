"""Prefetch PDB/mmCIF structures for Phase-0 runs.

Defaults to the 42-target DeepAllo test set in data/deepallo_test_ids.txt.

Downloads:
- mmCIF to .cache/alloflow_lite/pdb/mmcif/<pdb_id>.cif (always)
- PDB to   test_results/pdbs/<PDB_ID>.pdb (best-effort; not all entries have PDB)

Usage:
  PYTHONPATH=$PWD python scripts/prefetch_structures.py            # default set
  PYTHONPATH=$PWD python scripts/prefetch_structures.py --targets 3BCR 1KFL
  PYTHONPATH=$PWD python scripts/prefetch_structures.py --from-file my_ids.txt
  PYTHONPATH=$PWD python scripts/prefetch_structures.py --workers 8 --convert-pdb

If --convert-pdb is used and ProDy is installed, mmCIF is converted to PDB for
entries that lack a legacy PDB file, avoiding conversion during runs.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alloflow_lite.net_utils import download_mmcif_to, session_with_retries  # noqa: E402


def _read_default_ids() -> Tuple[str, ...]:
    manifest = REPO_ROOT / "data" / "deepallo_test_ids.txt"
    ids: list[str] = []
    with manifest.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                pdb_id, _chain = line.split(":", 1)
            except ValueError:
                continue
            ids.append(pdb_id.upper())
    # Deduplicate while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for pid in ids:
        if pid not in seen:
            out.append(pid)
            seen.add(pid)
    return tuple(out)


def _read_ids_from_file(path: Path) -> Tuple[str, ...]:
    """Read a file of IDs in either PDB_ID or PDB_ID:CHAIN format."""
    ids: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            pid = line.split(":", 1)[0].upper()
            if len(pid) == 4:
                ids.append(pid)
    # Deduplicate
    seen: set[str] = set()
    out: list[str] = []
    for pid in ids:
        if pid not in seen:
            out.append(pid)
            seen.add(pid)
    return tuple(out)


def _download_pdb_legacy(pid: str, dest: Path) -> bool:
    """Try to fetch legacy .pdb from RCSB; returns True if saved."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    url = f"https://files.rcsb.org/download/{pid}.pdb"
    try:
        sess = session_with_retries()
        resp = sess.get(url, timeout=(10, 60))
        if resp.status_code == 200 and resp.content:
            dest.write_bytes(resp.content)
            return True
    except requests.exceptions.RequestException:
        return False
    return False


def _maybe_convert_cif_to_pdb(cif_path: Path, pdb_path: Path) -> bool:
    """Best-effort mmCIF→PDB conversion using ProDy if installed."""
    try:
        from prody import LOGGER, confProDy, parseMMCIF, writePDB  # type: ignore
    except Exception:
        return False

    try:
        confProDy(verbosity="none")
        LOGGER.verbosity = "none"
        structure = parseMMCIF(str(cif_path))
        if structure is None:
            return False
        writePDB(str(pdb_path), structure)
        return pdb_path.exists() and pdb_path.stat().st_size > 0
    except Exception:
        return False


def prefetch(ids: Iterable[str], *, workers: int, convert_pdb: bool) -> None:
    ids_unique = list(dict.fromkeys([pid.upper() for pid in ids if len(pid) == 4]))
    if not ids_unique:
        print("No valid PDB IDs provided.")
        return

    cif_root = REPO_ROOT / ".cache" / "alloflow_lite" / "pdb" / "mmcif"
    pdb_root = REPO_ROOT / "test_results" / "pdbs"
    cif_root.mkdir(parents=True, exist_ok=True)
    pdb_root.mkdir(parents=True, exist_ok=True)

    def _task(pid: str) -> Tuple[str, bool, bool]:
        ok_cif = False
        ok_pdb = False
        try:
            cif_path = cif_root / f"{pid.lower()}.cif"
            if not (cif_path.exists() and cif_path.stat().st_size > 0):
                download_mmcif_to(pid, cif_path)
            ok_cif = True
        except Exception as e:
            print(f"[mmCIF] {pid}: {e}")

        try:
            pdb_path = pdb_root / f"{pid}.pdb"
            if not (pdb_path.exists() and pdb_path.stat().st_size > 0):
                ok_pdb = _download_pdb_legacy(pid, pdb_path)
            else:
                ok_pdb = True
            if (not ok_pdb) and convert_pdb and ok_cif:
                ok_pdb = _maybe_convert_cif_to_pdb(cif_path, pdb_path)
        except Exception as e:
            print(f"[PDB] {pid}: {e}")

        return pid, ok_cif, ok_pdb

    futures = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for pid in ids_unique:
            futures.append(ex.submit(_task, pid))

        done = 0
        total = len(futures)
        for fut in as_completed(futures):
            done += 1
            pid, ok_cif, ok_pdb = fut.result()
            status = []
            status.append("cif" if ok_cif else "cif:fail")
            status.append("pdb" if ok_pdb else "pdb:skip")
            print(f"[{done}/{total}] {pid} -> {', '.join(status)}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Prefetch PDB/mmCIF files for Phase-0 runs")
    p.add_argument("--targets", nargs="*", help="Optional list of PDB IDs to fetch (e.g., 3BCR 1KFL)")
    p.add_argument("--from-file", type=str, help="Path to a file of PDB IDs or PDB:CHAIN entries")
    p.add_argument("--workers", type=int, default=4, help="Parallel download workers (default: 4)")
    p.add_argument("--convert-pdb", action="store_true", help="Convert mmCIF→PDB if legacy PDB is missing (needs ProDy)")
    args = p.parse_args(argv)

    ids: Tuple[str, ...]
    if args.targets:
        ids = tuple(pid.upper() for pid in args.targets)
    elif args.from_file:
        ids = _read_ids_from_file(Path(args.from_file))
    else:
        ids = _read_default_ids()

    print(f"Prefetching {len(ids)} PDB IDs...")
    prefetch(ids, workers=args.workers, convert_pdb=args.convert_pdb)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

