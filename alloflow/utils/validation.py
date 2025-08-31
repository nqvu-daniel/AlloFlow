"""Validation utilities for AlloFlow."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.exceptions import ProteinValidationError
from ..core.protein import Protein

logger = logging.getLogger(__name__)


def validate_protein_file(file_path: str) -> bool:
    """Validate protein file format and content.
    
    Args:
        file_path: Path to protein structure file
        
    Returns:
        True if file is valid
        
    Raises:
        ProteinValidationError: If file is invalid
    """
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise ProteinValidationError(f"Protein file not found: {file_path}")
    
    if file_path.suffix.lower() not in ['.pdb', '.ent']:
        raise ProteinValidationError(f"Unsupported file format: {file_path.suffix}")
    
    # Basic PDB format validation
    try:
        coords, sequence = parse_pdb_file(file_path)
        
        if len(coords) == 0:
            raise ProteinValidationError("No coordinates found in PDB file")
        
        if len(sequence) == 0:
            raise ProteinValidationError("No sequence found in PDB file")
        
        if len(coords) != len(sequence):
            logger.warning(
                f"Coordinate count ({len(coords)}) != sequence length ({len(sequence)})"
            )
        
        return True
        
    except Exception as e:
        raise ProteinValidationError(f"Invalid PDB file: {e}") from e


def parse_pdb_file(file_path: Path) -> Tuple[np.ndarray, str]:
    """Parse PDB file to extract coordinates and sequence.
    
    Args:
        file_path: Path to PDB file
        
    Returns:
        Tuple of (coordinates, sequence)
    """
    
    coordinates = []
    residues = []
    seen_residues = set()
    
    # Three-letter to one-letter amino acid code mapping
    aa_map = {
        'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
        'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
        'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
        'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    }
    
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                # Extract CA coordinates
                try:
                    x = float(line[30:38])
                    y = float(line[38:46]) 
                    z = float(line[46:54])
                    coordinates.append([x, y, z])
                    
                    # Extract residue information
                    res_name = line[17:20].strip()
                    res_num = int(line[22:26])
                    chain_id = line[21]
                    
                    res_key = (chain_id, res_num)
                    if res_key not in seen_residues:
                        seen_residues.add(res_key)
                        aa_code = aa_map.get(res_name, 'X')
                        residues.append(aa_code)
                
                except (ValueError, IndexError) as e:
                    logger.warning(f"Failed to parse line: {line.strip()}: {e}")
                    continue
    
    if not coordinates:
        raise ValueError("No CA atoms found in PDB file")
    
    return np.array(coordinates), ''.join(residues)


def create_protein_from_pdb(file_path: str, pdb_id: Optional[str] = None) -> Protein:
    """Create Protein object from PDB file.
    
    Args:
        file_path: Path to PDB file
        pdb_id: Custom protein ID (uses filename if not provided)
        
    Returns:
        Validated Protein object
    """
    
    file_path = Path(file_path)
    
    # Validate file
    validate_protein_file(str(file_path))
    
    # Parse PDB
    coordinates, sequence = parse_pdb_file(file_path)
    
    # Use filename as PDB ID if not provided
    if pdb_id is None:
        pdb_id = file_path.stem
    
    # Create protein
    protein = Protein(
        pdb_id=pdb_id,
        sequence=sequence,
        structure=coordinates,
        chain_id='A',  # Default to chain A
        metadata={
            "source_file": str(file_path),
            "n_atoms": len(coordinates),
        }
    )
    
    logger.info(f"Created protein {pdb_id}: {len(sequence)} residues, {len(coordinates)} atoms")
    
    return protein


def validate_protein_sizes(proteins: List[Protein], pipeline_mode: str) -> List[Protein]:
    """Validate protein sizes for pipeline mode.
    
    Args:
        proteins: List of proteins to validate
        pipeline_mode: Pipeline mode ('lite' or 'full')
        
    Returns:
        List of valid proteins
    """
    
    if pipeline_mode == "lite":
        min_size, max_size = 10, 1000
    elif pipeline_mode == "full":
        min_size, max_size = 10, 2000
    else:
        raise ValueError(f"Unknown pipeline mode: {pipeline_mode}")
    
    valid_proteins = []
    
    for protein in proteins:
        size = protein.get_residue_count()
        
        if size < min_size:
            logger.warning(f"Protein {protein.pdb_id} too small: {size} residues")
            continue
        
        if size > max_size:
            logger.warning(f"Protein {protein.pdb_id} too large: {size} residues")
            continue
        
        valid_proteins.append(protein)
    
    logger.info(f"Validated {len(valid_proteins)}/{len(proteins)} proteins for {pipeline_mode} mode")
    
    return valid_proteins


def check_sequence_structure_consistency(protein: Protein) -> Dict[str, bool]:
    """Check consistency between sequence and structure.
    
    Args:
        protein: Protein to check
        
    Returns:
        Dictionary of consistency checks
    """
    
    sequence_length = len(protein.sequence)
    structure_length = protein.structure.shape[0]
    
    results = {
        "lengths_match": sequence_length == structure_length,
        "reasonable_ratio": 0.8 <= structure_length / sequence_length <= 1.2,
        "no_gaps": 'X' not in protein.sequence,
        "valid_coordinates": np.isfinite(protein.structure).all(),
        "reasonable_size": 10 <= sequence_length <= 5000,
    }
    
    results["overall_valid"] = all(results.values())
    
    return results


def estimate_computational_requirements(
    protein: Protein, 
    pipeline_mode: str,
    n_conformers: int = 20
) -> Dict[str, float]:
    """Estimate computational requirements for protein.
    
    Args:
        protein: Input protein
        pipeline_mode: Pipeline mode ('lite' or 'full')
        n_conformers: Number of conformers to generate
        
    Returns:
        Dictionary of estimated requirements
    """
    
    n_residues = protein.get_residue_count()
    
    if pipeline_mode == "lite":
        # ProDy NMA scales roughly quadratically with size
        ensemble_time = min(120.0, (n_residues / 100) ** 1.5 * 30.0)
        feature_time = min(180.0, n_conformers * 5.0)
        prediction_time = 5.0
        
        memory_mb = n_residues * n_conformers * 0.001 + 200  # Base memory
        
    elif pipeline_mode == "full":
        # Flow models scale differently
        ensemble_time = min(600.0, n_conformers * 10.0)
        feature_time = min(300.0, n_conformers * 8.0)
        prediction_time = 15.0
        
        memory_mb = n_residues * n_conformers * 0.005 + 2000  # GPU memory
        
    else:
        raise ValueError(f"Unknown pipeline mode: {pipeline_mode}")
    
    total_time = ensemble_time + feature_time + prediction_time
    
    return {
        "total_runtime_seconds": total_time,
        "ensemble_time": ensemble_time,
        "feature_time": feature_time,
        "prediction_time": prediction_time,
        "memory_mb": memory_mb,
        "feasible": total_time < (300 if pipeline_mode == "lite" else 900),
    }