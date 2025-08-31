"""Pytest configuration and fixtures for AlloFlow tests."""

import asyncio
import pytest
import numpy as np
from pathlib import Path

from alloflow.core.protein import Protein
from alloflow.core.ensemble import Ensemble, Conformer
from alloflow.core.features import FeatureMatrix


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def small_protein():
    """Small test protein (50 residues)."""
    # Generate realistic CA coordinates
    coords = np.random.randn(50, 3) * 5 + np.array([0, 0, 0])
    
    return Protein(
        pdb_id="TEST",
        sequence="ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL",
        structure=coords,
        chain_id="A"
    )


@pytest.fixture
def medium_protein():
    """Medium test protein (200 residues)."""
    coords = np.random.randn(200, 3) * 8 + np.array([10, 10, 10])
    sequence = "A" * 200  # Simple polyalanine for testing
    
    return Protein(
        pdb_id="MED_TEST",
        sequence=sequence,
        structure=coords,
        chain_id="A"
    )


@pytest.fixture
def test_ensemble(small_protein):
    """Test ensemble with 5 conformers."""
    conformers = []
    
    for i in range(5):
        # Add small random displacements to create different conformers
        displaced_coords = small_protein.structure + np.random.randn(50, 3) * 0.5
        
        conformer = Conformer(
            id=f"test_conf_{i:02d}",
            coordinates=displaced_coords,
            energy=-100.0 + i * 5.0,  # Fake energy values
            rmsd_from_reference=i * 0.3,
            metadata={"method": "test", "index": i}
        )
        conformers.append(conformer)
    
    return Ensemble(
        protein_id=small_protein.pdb_id,
        conformers=conformers,
        method="test_method",
        temperature=300.0,
        parameters={"test_param": 1.0},
        metadata={"sequence": small_protein.sequence}
    )


@pytest.fixture
def test_features():
    """Test feature matrix."""
    # 10 pockets × 23 features (FPocket dimension)
    matrix = np.random.randn(10, 23)
    
    feature_names = [f"feature_{i}" for i in range(23)]
    
    return FeatureMatrix(
        matrix=matrix,
        feature_names=feature_names,
        extractor_info=[{
            "name": "test_extractor",
            "dimension": 23,
            "start_idx": 0,
            "end_idx": 23,
        }],
        ensemble_id="TEST",
        n_pockets=10
    )


@pytest.fixture
def config_lite():
    """Lite mode configuration for testing."""
    return {
        "mode": "lite",
        "max_runtime": 60,  # Short for testing
        "ensemble_engine": "prody_nma",
        "n_conformers": 5,
        "ensemble_params": {
            "n_modes": 10,
            "cutoff": 12.0,
            "gamma": 1.0,
            "temperature": 300.0,
        },
        "feature_extractors": ["fpocket"],
        "feature_params": {
            "fpocket": {
                "min_radius": 3.0,
                "max_radius": 6.0,
            }
        },
        "prediction_model": "xgboost",
        "prediction_params": {
            "calibrated": False,  # Skip calibration for testing
        }
    }


@pytest.fixture
def temp_dir(tmp_path):
    """Temporary directory for test files."""
    return tmp_path


@pytest.fixture
def sample_pdb_content():
    """Sample PDB file content for testing."""
    return """HEADER    TEST PROTEIN                            01-JAN-25   TEST
ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 20.00           C  
ATOM      2  CA  ARG A   2      11.500  10.500  10.200  1.00 20.00           C  
ATOM      3  CA  ASN A   3      13.000  11.000  10.400  1.00 20.00           C  
ATOM      4  CA  ASP A   4      14.500  11.500  10.600  1.00 20.00           C  
ATOM      5  CA  CYS A   5      16.000  12.000  10.800  1.00 20.00           C  
END
"""


@pytest.fixture
def sample_pdb_file(temp_dir, sample_pdb_content):
    """Sample PDB file for testing."""
    pdb_file = temp_dir / "test.pdb"
    with open(pdb_file, 'w') as f:
        f.write(sample_pdb_content)
    return pdb_file