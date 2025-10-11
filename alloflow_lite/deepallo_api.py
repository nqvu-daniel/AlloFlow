import argparse
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests


# Ensure vendored DeepAllo utils are importable without modifying vendor code
_PKG_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_ROOT.parent
_VENDOR_ROOT = (_REPO_ROOT / "vendor" / "deepallo-main").resolve()
if str(_VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_VENDOR_ROOT))

# Delayed imports for heavy deps to keep import time light
from utils.extract_sequence import extract_sequence  # type: ignore
from utils.pocket_feature import pocket_feature  # type: ignore
from utils.pocket_coordinates import pocket_coordinates  # type: ignore
from .net_utils import sequence_indices_safe


_MODEL_CACHE: Dict[Tuple[str, str, str], Tuple[Path, Path]] = {}


FPOCKET_FEATURE_NAMES: Tuple[str, ...] = (
    "score",
    "druggability_score",
    "alpha_spheres",
    "sasa_total",
    "sasa_polar",
    "sasa_apolar",
    "volume",
    "hydrophobic_density",
    "alpha_radius_mean",
    "alpha_solvent_access_mean",
    "alpha_apolar_proportion",
    "hydrophobicity_score",
    "volume_score",
    "polarity_score",
    "charge_score",
    "polar_atoms_proportion",
    "alpha_density",
    "com_alpha_max_dist",
    "flexibility",
)


@dataclass
class DeepAlloPaths:
    models_deepallo: Path = _REPO_ROOT / "models" / "deepallo"
    models_autogluon: Path = _REPO_ROOT / "models" / "autogluon"
    cache_dir: Path = _REPO_ROOT / ".cache" / "alloflow_lite"


@dataclass
class PredictConfig:
    chain_id: str
    device: Optional[str] = None  # "cuda:0" or "cpu"; autodetect if None
    fpocket_bin: str = "fpocket"
    keep_fpocket_output: bool = True
    # When True, do not attempt network downloads; require files locally
    local_files_only: bool = False
    # Allow overriding HF repos if needed
    hf_repo_mtl: str = "cosbi-ku/deepallo-mtl"
    hf_mtl_filename: str = "prot-bert-deepallo-mtl.bin"
    hf_repo_automl: str = "danielqvu/deepallo-automl"
    hf_repo_automl_fallbacks: Tuple[str, ...] = ("cosbi-ku/deepallo-automl",)
    # For vendor mapping: RCSB mmCIF lookups require PDB ID, not local filename
    mapping_pdb_id: Optional[str] = None
    # Lane controls
    compute_plm: bool = True        # if False, skip PLM embedding (sequence-only lane)
    compute_proba: bool = True      # if False, skip AutoML scoring


def _ensure_dirs(paths: DeepAlloPaths) -> None:
    paths.models_deepallo.mkdir(parents=True, exist_ok=True)
    paths.models_autogluon.mkdir(parents=True, exist_ok=True)
    paths.cache_dir.mkdir(parents=True, exist_ok=True)


def _select_device(preferred: Optional[str]) -> str:
    # Allow explicit override via env var
    env_override = os.environ.get("ALLOFLOW_LITE_DEVICE")
    if env_override:
        return env_override
    # Lazy import torch to avoid overhead on import
    import torch  # type: ignore

    if preferred:
        return preferred
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _download_models(paths: DeepAlloPaths, cfg: PredictConfig) -> Tuple[Path, Path]:
    """Download MTL weights and AutoGluon snapshot via HF Hub if needed.

    Returns (mtl_weights_path, automl_dir).
    """
    cache_key = (
        cfg.hf_repo_mtl,
        cfg.hf_mtl_filename,
        cfg.hf_repo_automl,
        cfg.hf_repo_automl_fallbacks,
    )
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore

    # Allow slower connections to complete model downloads; user can override
    os.environ.setdefault("HF_HUB_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_READ_TIMEOUT", "60")

    _ensure_dirs(paths)

    mtl_local = paths.models_deepallo / cfg.hf_mtl_filename
    if mtl_local.exists():
        mtl_path = mtl_local
    else:
        mtl_path = Path(
            hf_hub_download(
                repo_id=cfg.hf_repo_mtl,
                filename=cfg.hf_mtl_filename,
                local_dir=str(paths.models_deepallo),
                local_dir_use_symlinks=False,
                local_files_only=cfg.local_files_only,
            )
        )

    tried_repos: List[str] = []
    automl_dir: Optional[Path] = None
    repo_candidates = [cfg.hf_repo_automl, *cfg.hf_repo_automl_fallbacks]

    last_error: Optional[Exception] = None
    for repo_id in repo_candidates:
        tried_repos.append(repo_id)
        automl_root = paths.models_autogluon.joinpath(*repo_id.split("/"))
        existing_snapshots = sorted(automl_root.glob("**/predictor.pkl"))
        if existing_snapshots:
            automl_dir = existing_snapshots[0].parent
            break
        try:
            automl_dir = Path(
                snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(paths.models_autogluon),
                    local_files_only=cfg.local_files_only,
                    local_dir_use_symlinks=False,
                    resume_download=True,
                )
            )
            break
        except requests.exceptions.ReadTimeout as exc:  # pragma: no cover - network
            raise RuntimeError(
                "Timed out downloading DeepAllo AutoML weights from Hugging Face. "
                "Retry after exporting HF_HUB_READ_TIMEOUT=120 (or similar)."
            ) from exc
        except Exception as exc:  # pragma: no cover - network
            last_error = exc
            continue

    if automl_dir is None:
        repos_msg = ", ".join(tried_repos)
        raise RuntimeError(
            "Unable to download DeepAllo AutoML weights. Tried repos: "
            f"{repos_msg}."
        ) from last_error

    _MODEL_CACHE[cache_key] = (mtl_path, automl_dir)
    return mtl_path, automl_dir


def _run_fpocket(pdb_path: Path, chain_id: str, fpocket_bin: str, out_root: Path) -> Path:
    """Run fpocket to generate pockets for given PDB and chain.

    fpocket creates a "<pdb_basename>_out" folder next to the PDB by default.
    We move/rename it into `out_root` for isolation.
    Returns the final pocket directory path (ending with "_out").
    """
    import shutil
    import subprocess

    out_root.mkdir(parents=True, exist_ok=True)
    pdb_path = pdb_path.resolve()
    workdir = pdb_path.parent
    pdb_basename = pdb_path.stem

    # Run fpocket in-place; restrict to chain
    subprocess.run(
        [fpocket_bin, "-f", str(pdb_path), "-k", chain_id],
        check=True,
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    produced_dir = workdir / f"{pdb_basename}_out"
    if not produced_dir.exists():
        raise RuntimeError("fpocket did not produce expected output directory.")

    final_dir = out_root / produced_dir.name
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.move(str(produced_dir), str(out_root))
    return final_dir


def _ensure_fpocket(fpocket_bin: str) -> None:
    import shutil

    if shutil.which(fpocket_bin) is None:
        raise RuntimeError(
            "fpocket binary not found in PATH. Install via conda-forge:\n"
            "  conda config --add channels conda-forge\n"
            "  conda install fpocket"
        )


def _get_fpocket_version(fpocket_bin: str) -> str:
    import subprocess

    errors: List[str] = []
    try:
        proc = subprocess.run(
            [fpocket_bin, "-V"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        out = (proc.stdout or "").strip()
        if out:
            return out.splitlines()[0]
    except Exception as exc:
        errors.append(f"-V probe failed: {exc!r}")

    try:
        proc = subprocess.run(
            [fpocket_bin, "-h"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        out = (proc.stdout or "").strip()
        for line in out.splitlines():
            if line.lower().startswith("fpocket") or "FPOCKET" in line.upper():
                return line.strip()
    except Exception as exc:
        errors.append(f"-h probe failed: {exc!r}")

    if errors:
        warnings.warn(
            "Unable to determine fpocket version; proceeding without version metadata. "
            + " | ".join(errors),
            RuntimeWarning,
        )

    return ""


def _list_pocket_files(pocket_dir: Path) -> List[Path]:
    pockets = sorted(pocket_dir.glob("pockets/*.pdb"), key=_pocket_index_from_name)
    return pockets


def _pocket_index_from_name(pocket_pdb_path: Path) -> int:
    name = pocket_pdb_path.name  # e.g., "pocket1_atm.pdb"
    try:
        return int(name.split("pocket")[-1].split("_")[0])
    except Exception:
        return 10**9  # send malformed names to end


def _parse_pocket_residue_indices(pocket_pdb_paths: List[Path]) -> List[List[str]]:
    residue_indices: List[List[str]] = []
    for p in pocket_pdb_paths:
        res_set = set()
        with p.open("r") as fh:
            for line in fh:
                if line.startswith("ATOM"):
                    res_index = line[22:26].strip()
                    res_set.add(res_index)
        if res_set:
            def _sort_key(x: str) -> tuple:
                digits = "".join(ch for ch in x if ch.isdigit())
                num = int(digits) if digits else 999999
                suffix = x[len(digits):] if digits and x.startswith(digits) else x
                return (num, suffix)

            residue_indices.append(sorted(res_set, key=_sort_key))
    return residue_indices


def _pocket_centroid_and_size(pocket_pdb_path: Path) -> Tuple[Optional[Tuple[float, float, float]], int]:
    cnt = 0
    sx = sy = sz = 0.0
    with pocket_pdb_path.open("r") as fh:
        for line in fh:
            if line.startswith("ATOM"):
                cnt += 1
                sx += float(line[30:38])
                sy += float(line[38:46])
                sz += float(line[46:54])
    if cnt == 0:
        return None, 0
    return (sx / cnt, sy / cnt, sz / cnt), cnt


def _build_encoder_and_tokenizer(device: str, mtl_weights_path: Path):
    import os
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from transformers import AutoModel, BertTokenizer  # type: ignore

    class MultiTaskModel(nn.Module):
        def __init__(self, model_name: str, num_labels_task1: int, num_labels_task2: int):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name)
            self.head1 = nn.Linear(self.encoder.config.hidden_size, num_labels_task1)
            self.head2 = nn.Linear(self.encoder.config.hidden_size, num_labels_task2)

        def forward(self, input1=None, input2=None):
            output1 = output2 = None
            enc1 = enc2 = None
            if input1 is not None:
                enc1 = self.encoder(**input1).last_hidden_state
                output1 = self.head1(enc1)
            if input2 is not None:
                enc2 = self.encoder(**input2).last_hidden_state
                output2 = self.head2(enc2)
            return (output1, output2), (enc1, enc2)

    # Prefer local base ProtBERT weights if available to avoid network flakiness
    repo_root = Path(__file__).resolve().parents[1]
    default_base = repo_root / "vendor" / "deepallo-main" / "prot_bert_base"
    base_override = os.environ.get("ALLOFLOW_LITE_PROT_BERT_DIR")
    base_path: Path | str = base_override if base_override else (
        str(default_base) if default_base.exists() else "Rostlab/prot_bert_bfd"
    )

    tokenizer = BertTokenizer.from_pretrained(base_path, do_lower_case=False)
    model = MultiTaskModel(base_path, 2, 3)
    state_dict = torch.load(str(mtl_weights_path), map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model, tokenizer


def _embed_sequence_pockets(
    sequence: str,
    pockets_residue_indices: List[List[str]],
    seq_indices_map: Dict[str, int],
    device: str,
    mtl_weights_path: Path,
) -> List[List[Any]]:
    import numpy as np  # type: ignore
    import torch  # type: ignore

    model, tokenizer = _build_encoder_and_tokenizer(device, mtl_weights_path)
    poc_res_emb: List[List[Any]] = []

    with torch.no_grad():
        seq = " ".join(sequence)
        # Vendor-aligned: rely on tokenizer defaults with padding='max_length'
        # (Note: may emit a padding warning on some versions; behavior matches vendor pipeline.)
        encoding = tokenizer.batch_encode_plus([seq], add_special_tokens=True, padding="max_length")
        input_ids = torch.tensor(encoding["input_ids"]).to(device)
        attention_mask = torch.tensor(encoding["attention_mask"]).to(device)
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        _, (last_hidden_state, _) = model(input1=inputs)
        embedding = last_hidden_state.cpu().numpy()

        seq_len = int((attention_mask[0] == 1).sum())
        token_emb = embedding[0][1 : seq_len - 1]

        for residues in pockets_residue_indices:
            cur_poc_emb: List[Any] = []
            add_pocket = True
            for res_idx in residues:
                if res_idx not in seq_indices_map:
                    add_pocket = False
                    break
                token = token_emb[seq_indices_map[res_idx]]
                cur_poc_emb.append(token)
            if add_pocket and len(cur_poc_emb) > 0:
                poc_res_emb.append(cur_poc_emb)

    # free GPU memory proactively
    del model
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return poc_res_emb


def _build_tabular_features(
    poc_res_emb: List[List[Any]],
    pocket_coords: List[List[Any]],
    pocket_features_vec: List[List[float]],
):
    import numpy as np  # type: ignore

    combined_vectors: List[np.ndarray] = []
    lane_vectors: List[Dict[str, np.ndarray]] = []

    upper = min(len(poc_res_emb), len(pocket_coords), len(pocket_features_vec))
    for i in range(upper):
        seq_embs = []
        for j in range(min(len(poc_res_emb[i]), len(pocket_coords[i]))):
            seq_embs.append(poc_res_emb[i][j])
        if not seq_embs:
            continue

        seq_emb = np.asarray(seq_embs, dtype=np.float32).mean(axis=0)
        fpocket_vec = np.asarray(pocket_features_vec[i], dtype=np.float32)
        combined = np.concatenate((seq_emb, fpocket_vec)).astype(np.float32, copy=False)

        # Canonical lane keys (preferred)
        lane_entry: Dict[str, np.ndarray] = {
            "plm": seq_emb,          # embedding lane (ProtBERT mean)
            "geom": fpocket_vec,     # geometric lane (fpocket 19-D)
            "fused": combined,       # concatenated vector for AutoML
        }
        # Legacy aliases for backward compatibility
        lane_entry["fpocket"] = fpocket_vec
        lane_entry["combined"] = combined

        lane_vectors.append(lane_entry)
        combined_vectors.append(combined)

    return combined_vectors, lane_vectors


def compute_plm_for_residue_sets(
    pdb_path: str,
    chain_id: str,
    residue_index_sets: Sequence[Sequence[str]],
    *,
    cfg: Optional[PredictConfig] = None,
    paths: Optional[DeepAlloPaths] = None,
) -> List[List[float]]:
    """Compute per-set PLM (ProtBERT) vectors once for a chain.

    Pools per-residue embeddings across each residue-index set. This is
    sequence-only and independent of conformation.
    """
    pdb_path_obj = Path(pdb_path).resolve()
    if paths is None:
        paths = DeepAlloPaths()
    if cfg is None:
        cfg = PredictConfig(chain_id=chain_id)
    _ensure_dirs(paths)

    device = _select_device(cfg.device)
    try:
        if os.environ.get("ALLOFLOW_LITE_DEVICE_LOG", "1") != "0":
            print(f"[AlloFlow][PLM] device={device}")
    except Exception as exc:
        warnings.warn(f"[AlloFlow][PLM] Failed to log device selection: {exc!r}", RuntimeWarning)
    mtl_weights_path, _ = _download_models(paths, cfg)

    sequence = extract_sequence(str(pdb_path_obj), chain_id)
    if len(sequence) <= 10:
        raise RuntimeError("Sequence is too short.")
    mapping_pdb_id = cfg.mapping_pdb_id or pdb_path_obj.stem
    seq_indices_map = sequence_indices_safe(
        mapping_pdb_id,
        chain_id,
        pdb_dir=pdb_path_obj.parent,
        cache_root=paths.cache_dir,
        local_files_only=cfg.local_files_only,
    )

    poc_res_emb = _embed_sequence_pockets(
        sequence, residue_index_sets, seq_indices_map, device, mtl_weights_path
    )
    # mean-pool residues per set
    pooled: List[List[float]] = []
    import numpy as np  # type: ignore
    for res_emb in poc_res_emb:
        if not res_emb:
            pooled.append([])
            continue
        arr = np.asarray(res_emb, dtype=np.float32)
        pooled.append(arr.mean(axis=0).astype(np.float32).tolist())
    return pooled


def _predict_probas_ag(X: List[Any], automl_dir: Path) -> List[float]:
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore
    from autogluon.tabular import TabularDataset, TabularPredictor  # type: ignore

    X_np = np.array(X)
    if X_np.size == 0:
        return []
    df = pd.DataFrame(X_np, columns=[str(i) for i in range(1, X_np.shape[1] + 1)])
    test_data = TabularDataset(df)
    predictor = TabularPredictor.load(str(automl_dir))
    proba_df = predictor.predict_proba(test_data)
    if hasattr(proba_df, "to_numpy"):
        y_pred = proba_df.to_numpy()[:, 1]
    else:
        # AutoGluon 1.4+ returns a pandas DataFrame; older versions may yield ndarray
        y_pred = np.asarray(proba_df)[:, 1]
    return [float(x) for x in y_pred]


def _fpocket_feature_dict(values: Sequence[float]) -> Dict[str, float]:
    mapped: Dict[str, float] = {}
    for idx, name in enumerate(FPOCKET_FEATURE_NAMES):
        if idx < len(values):
            try:
                mapped[name] = float(values[idx])
            except (TypeError, ValueError):
                continue
    return mapped


def predict_all_pockets(
    pdb_path: str,
    chain_id: str,
    *,
    cfg: Optional[PredictConfig] = None,
    paths: Optional[DeepAlloPaths] = None,
) -> Dict[str, Any]:
    """Run the DeepAllo baseline end-to-end and return a full pocket list.

    Returns a dictionary with keys:
    - pockets: list of {index, probability, residue_indices, centroid, size_atoms}
    - meta: info about sequence length, pocket_count, paths used
    """
    pdb_path_obj = Path(pdb_path).resolve()
    if paths is None:
        paths = DeepAlloPaths()
    if cfg is None:
        cfg = PredictConfig(chain_id=chain_id)
    _ensure_dirs(paths)

    device = _select_device(cfg.device)
    try:
        if os.environ.get("ALLOFLOW_LITE_DEVICE_LOG", "1") != "0":
            print(f"[DeepAllo] device={device}")
    except Exception as exc:
        warnings.warn(f"[DeepAllo] Failed to log device selection: {exc!r}", RuntimeWarning)
    mtl_weights_path, automl_dir = _download_models(paths, cfg)

    # Prepare fpocket output directory inside cache
    fpocket_root = paths.cache_dir / "fpocket"
    fpocket_root.mkdir(parents=True, exist_ok=True)
    _ensure_fpocket(cfg.fpocket_bin)
    fpocket_version = _get_fpocket_version(cfg.fpocket_bin)
    pocket_dir = _run_fpocket(pdb_path_obj, chain_id, cfg.fpocket_bin, fpocket_root)

    # Enumerate pockets and features
    pocket_pdb_paths = _list_pocket_files(pocket_dir)
    if len(pocket_pdb_paths) <= 2:
        raise RuntimeError("Too few pockets extracted (<=2).")

    residue_indices = _parse_pocket_residue_indices(pocket_pdb_paths)
    # fpocket info.txt
    info_path = pocket_dir / f"{pdb_path_obj.stem}_info.txt"
    pocket_feats = pocket_feature(str(info_path))

    # Optional sequence/PLM lane
    poc_res_emb: List[List[List[float]]] = []
    X_tab: List[Any] = []
    lane_vectors: List[Dict[str, Any]] = []
    probs: List[float] = []

    if cfg.compute_plm:
        sequence = extract_sequence(str(pdb_path_obj), chain_id)
        if len(sequence) <= 10:
            raise RuntimeError("Sequence is too short.")
        mapping_id = cfg.mapping_pdb_id or pdb_path_obj.stem
        seq_indices_map = sequence_indices_safe(
            mapping_id,
            chain_id,
            pdb_dir=pdb_path_obj.parent,
            cache_root=paths.cache_dir,
            local_files_only=cfg.local_files_only,
        )
        pocket_coord = pocket_coordinates(
            str(pdb_path_obj), str(pocket_dir / "pockets"), pdb_path_obj.stem, chain_id, residue_indices
        )
        poc_res_emb = _embed_sequence_pockets(sequence, residue_indices, seq_indices_map, device, mtl_weights_path)
        X_tab, lane_vectors = _build_tabular_features(poc_res_emb, pocket_coord, pocket_feats)
        if cfg.compute_proba:
            probs = _predict_probas_ag(X_tab, automl_dir)
        else:
            probs = [0.0 for _ in lane_vectors]
    else:
        # Geometry-only lane per pocket (no PLM, no probabilities)
        import numpy as np  # type: ignore
        for i in range(len(pocket_feats)):
            fpocket_vec = np.asarray(pocket_feats[i], dtype=np.float32)
            lane_entry: Dict[str, Any] = {
                "geom": fpocket_vec,
            }
            lane_entry["fpocket"] = fpocket_vec
            lane_vectors.append(lane_entry)
        probs = [0.0 for _ in lane_vectors]

    # Feature dimension metadata (both canonical and legacy)
    feature_dims = {
        "plm": (len(lane_vectors[0]["plm"]) if lane_vectors and "plm" in lane_vectors[0] else 0),
        "fpocket": len(lane_vectors[0].get("fpocket", [])) if lane_vectors else len(FPOCKET_FEATURE_NAMES),
        "tabular": (len(lane_vectors[0].get("combined", [])) if lane_vectors and "combined" in lane_vectors[0] else 0),
    }
    lane_dimensions = {
        "plm_dim": feature_dims["plm"],
        "geom_dim": (len(lane_vectors[0]["geom"]) if lane_vectors else len(FPOCKET_FEATURE_NAMES)),
        "fused_dim": (len(lane_vectors[0].get("fused", [])) if lane_vectors and "fused" in lane_vectors[0] else (feature_dims["plm"] + len(FPOCKET_FEATURE_NAMES) if feature_dims["plm"] else 0)),
    }

    # Build outputs aligned with pocket indices list
    results = []
    usable = min(len(pocket_pdb_paths), len(residue_indices), len(pocket_feats), len(lane_vectors), len(probs))
    for idx in range(usable):
        lane = lane_vectors[idx]
        prob = probs[idx]
        pocket_path = pocket_pdb_paths[idx]
        centroid, size_atoms = _pocket_centroid_and_size(pocket_path)
        fpocket_dict = _fpocket_feature_dict(pocket_feats[idx]) if idx < len(pocket_feats) else {}
        results.append(
            {
                "index": _pocket_index_from_name(pocket_path),
                "probability": float(prob),
                "residue_indices": residue_indices[idx],
                "centroid": list(centroid) if centroid else None,
                "size_atoms": int(size_atoms),
                "pocket_file": str(pocket_path),
                "fpocket_features": fpocket_dict,
                # Canonical lane vectors
                "plm_vec": lane.get("plm").tolist() if lane.get("plm") is not None else None,
                "geom_vec": lane.get("geom").tolist() if lane.get("geom") is not None else None,
                "fused_vec": lane.get("fused").tolist() if lane.get("fused") is not None else None,
                # Legacy aliases for downstream compatibility
                "plm_feature_mean": lane.get("plm").tolist() if lane.get("plm") is not None else None,
                "tabular_features": (lane.get("combined").tolist() if lane.get("combined") is not None else (lane.get("fused").tolist() if lane.get("fused") is not None else None)),
                "fpocket_vector": lane.get("fpocket").tolist() if lane.get("fpocket") is not None else (lane.get("geom").tolist() if lane.get("geom") is not None else None),
            }
        )

    # Sort by probability desc for convenience; preserve full vector
    results_sorted = sorted(results, key=lambda x: x["probability"], reverse=True)

    return {
        "pockets": results_sorted,
        "meta": {
            "sequence_length": (len(sequence) if cfg.compute_plm else None),
            "pocket_count": len(results_sorted),
            "device": device,
            "fpocket_bin": cfg.fpocket_bin,
            "fpocket_version": fpocket_version,
            "fpocket_dir": str(pocket_dir),
            "mtl_weights": str(mtl_weights_path),
            "automl_dir": str(automl_dir),
            # Legacy dims for back-compat
            "feature_dimensions": feature_dims,
            # Canonical lane dims and descriptors
            "lane_dimensions": lane_dimensions,
            "lanes": {
                "plm": {"model": "ProtBERT", "pooling": "mean"},
                "geom": {"source": "fpocket", "reducer": "identity"},
            },
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DeepAllo full pocket prediction (JSON)")
    parser.add_argument("--pdb", required=True, help="Path to PDB file")
    parser.add_argument("--chain", required=True, help="Chain ID (e.g., A)")
    parser.add_argument("--out", required=False, help="Write JSON result to this path")
    parser.add_argument("--cpu", action="store_true", help="Force CPU device")
    parser.add_argument("--local", action="store_true", help="Require local HF files only (no download)")
    args = parser.parse_args(argv)

    cfg = PredictConfig(
        chain_id=args.chain,
        device="cpu" if args.cpu else None,
        local_files_only=args.local,
    )
    try:
        result = predict_all_pockets(args.pdb, args.chain, cfg=cfg)
    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 2

    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
