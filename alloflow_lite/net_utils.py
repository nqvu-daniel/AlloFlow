from __future__ import annotations

import io
import os
import random
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def _session_with_retries(
    *,
    total: int = 6,
    connect: int = 6,
    read: int = 6,
    backoff_factor: float = 0.6,
    status_forcelist: Iterable[int] | None = (500, 502, 503, 504, 522, 524),
    allowed_methods: frozenset[str] | None = frozenset({"GET", "HEAD"}),
) -> requests.Session:
    retry = Retry(
        total=total,
        connect=connect,
        read=read,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=allowed_methods,
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=8)
    sess = requests.Session()
    sess.headers.update({
        "User-Agent": os.environ.get(
            "ALLOFLOW_LITE_UA",
            "AlloFlow-Lite (Phase-0) / requests",
        )
    })
    # Mount for both http and https
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(dest.parent), delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.replace(dest)


def _candidate_mmcif_paths(pdb_id: str, *, pdb_dir: Optional[Path], cache_root: Path) -> Iterable[Path]:
    pid = pdb_id.lower()
    if pdb_dir is not None:
        yield pdb_dir / f"{pid}.cif"
    # Legacy test_results location (if previous runs wrote here)
    yield Path("test_results") / "pdbs" / f"{pid}.cif"
    # Project cache
    yield cache_root / "pdb" / "mmcif" / f"{pid}.cif"


def _download_mmcif(
    pdb_id: str,
    dest: Path,
    *,
    timeout: tuple[float, float] = (10.0, 60.0),
) -> Path:
    pid = pdb_id.lower()
    urls = [
        f"https://files.rcsb.org/download/{pid}.cif",
        f"https://files.wwpdb.org/download/{pid}.cif",
        f"https://www.ebi.ac.uk/pdbe/entry-files/download/{pid}.cif",
    ]
    # Add a little jitter to avoid thundering herds on retries
    sess = _session_with_retries(backoff_factor=0.7)
    last_exc: Optional[Exception] = None
    # Shuffle mirrors per call to spread load
    urls_shuffled = list(urls)
    random.shuffle(urls_shuffled)
    for url in urls_shuffled:
        try:
            resp = sess.get(url, timeout=timeout)
            # Some mirrors may abruptly terminate TLS; retries already applied.
            if resp.status_code == 200 and resp.content:
                _atomic_write_bytes(dest, resp.content)
                return dest
            # If 404, try next mirror, otherwise keep raising to retry logic
        except requests.exceptions.SSLError as exc:
            last_exc = exc
            continue
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            continue

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to download mmCIF for {pdb_id}")


def download_mmcif_to(pdb_id: str, dest: Path) -> Path:
    """Public wrapper to download an mmCIF to a specific destination path.

    Uses resilient mirrors and retries; creates parent directories.
    """
    return _download_mmcif(pdb_id, dest)


def session_with_retries() -> requests.Session:
    """Return a requests session configured with sensible retries/backoff."""
    return _session_with_retries()


def sequence_indices_safe(
    pdb_id: str,
    chain_id: str,
    *,
    pdb_dir: Optional[Path],
    cache_root: Path,
    local_files_only: bool = False,
) -> Dict[str, int]:
    """Resilient variant of vendor.utils.sequence_indices.

    - Prefers local mmCIF near the input PDB, then project cache, then mirrors.
    - Retries transient TLS failures and uses multiple mirrors.
    - Returns mapping of PDB residue numbers (ATOM) to 0-based SEQRES indices.
    """
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict  # lazy import

    # Resolve mmCIF path
    mmcif_path: Optional[Path] = None
    for path in _candidate_mmcif_paths(pdb_id, pdb_dir=pdb_dir, cache_root=cache_root):
        if path.exists() and path.stat().st_size > 0:
            mmcif_path = path
            break

    if mmcif_path is None:
        mmcif_path = cache_root / "pdb" / "mmcif" / f"{pdb_id.lower()}.cif"
        if local_files_only:
            raise RuntimeError(
                f"mmCIF not found locally for {pdb_id}. Enable network or prefetch."
            )
        _download_mmcif(pdb_id, mmcif_path)

    mmcif_dict = MMCIF2Dict(str(mmcif_path))

    # Same fields as vendor; robust to missing keys
    raf_key = "_pdbx_poly_seq_scheme.pdb_seq_num"
    chain_key = "_pdbx_poly_seq_scheme.pdb_strand_id"
    seq_key = "_pdbx_poly_seq_scheme.seq_id"

    try:
        raf_data = mmcif_dict[raf_key]
        chain_data = mmcif_dict[chain_key]
        seq_data = mmcif_dict[seq_key]
    except KeyError as exc:
        raise RuntimeError(
            f"mmCIF missing required keys for {pdb_id}: {exc}"
        ) from exc

    # Filter by chain and build mapping
    mapping: Dict[str, int] = {}
    for pdb_seq_num, seq_id, strand in zip(raf_data, seq_data, chain_data):
        if strand != chain_id:
            continue
        if pdb_seq_num == "?":
            continue
        try:
            mapping[pdb_seq_num] = int(seq_id) - 1
        except Exception:
            continue

    return mapping
