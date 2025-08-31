"""Unit tests for core data structures."""

import numpy as np
import pytest

from alloflow.core.protein import Protein
from alloflow.core.ensemble import Ensemble, Conformer
from alloflow.core.features import FeatureMatrix
from alloflow.core.predictions import AllostericSite, PredictionResult
from alloflow.core.exceptions import ProteinValidationError


class TestProtein:
    """Test Protein data structure."""

    def test_valid_protein_creation(self):
        """Test creating a valid protein."""
        coords = np.random.randn(50, 3)
        protein = Protein(
            pdb_id="TEST",
            sequence="A" * 50,
            structure=coords,
            chain_id="A"
        )
        
        assert protein.pdb_id == "TEST"
        assert len(protein.sequence) == 50
        assert protein.structure.shape == (50, 3)
        assert protein.get_residue_count() == 50

    def test_sequence_validation(self):
        """Test sequence validation."""
        coords = np.random.randn(10, 3)
        
        # Valid sequence
        protein = Protein(
            pdb_id="TEST",
            sequence="ACDEFGHIKL",
            structure=coords
        )
        assert len(protein.sequence) == 10
        
        # Invalid sequence characters
        with pytest.raises(ValueError, match="Invalid amino acid"):
            Protein(
                pdb_id="TEST",
                sequence="ACDEFGXYZ",
                structure=coords
            )

    def test_structure_validation(self):
        """Test structure validation."""
        sequence = "A" * 10
        
        # Valid structure
        coords = np.random.randn(10, 3)
        protein = Protein(pdb_id="TEST", sequence=sequence, structure=coords)
        assert protein.structure.shape == (10, 3)
        
        # Invalid structure shape
        with pytest.raises(ValueError, match="shape"):
            Protein(
                pdb_id="TEST",
                sequence=sequence,
                structure=np.random.randn(10, 2)  # Wrong dimensions
            )
        
        # NaN coordinates
        coords_with_nan = np.random.randn(10, 3)
        coords_with_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            Protein(
                pdb_id="TEST",
                sequence=sequence,
                structure=coords_with_nan
            )

    def test_protein_methods(self, small_protein):
        """Test protein utility methods."""
        assert small_protein.get_residue_count() == 50
        assert small_protein.get_atom_count() == 50
        assert not small_protein.is_large_protein(threshold=100)
        assert small_protein.is_large_protein(threshold=30)
        
        # Test center of mass
        center = small_protein.get_center_of_mass()
        assert center.shape == (3,)
        assert np.isfinite(center).all()
        
        # Test radius of gyration
        rg = small_protein.get_radius_of_gyration()
        assert isinstance(rg, float)
        assert rg > 0


class TestConformer:
    """Test Conformer data structure."""

    def test_conformer_creation(self):
        """Test creating a conformer."""
        coords = np.random.randn(50, 3)
        
        conformer = Conformer(
            id="test_001",
            coordinates=coords,
            energy=-100.0,
            rmsd_from_reference=1.5
        )
        
        assert conformer.id == "test_001"
        assert conformer.coordinates.shape == (50, 3)
        assert conformer.energy == -100.0
        assert conformer.get_atom_count() == 50

    def test_rmsd_calculation(self):
        """Test RMSD calculation between conformers."""
        coords1 = np.random.randn(50, 3)
        coords2 = coords1 + 0.1  # Small displacement
        
        conf1 = Conformer(id="c1", coordinates=coords1)
        conf2 = Conformer(id="c2", coordinates=coords2)
        
        rmsd = conf1.calculate_rmsd(conf2)
        assert isinstance(rmsd, float)
        assert rmsd > 0


class TestEnsemble:
    """Test Ensemble data structure."""

    def test_ensemble_creation(self, test_ensemble):
        """Test creating an ensemble."""
        assert test_ensemble.protein_id == "TEST"
        assert test_ensemble.get_size() == 5
        assert test_ensemble.method == "test_method"

    def test_diversity_metrics(self, test_ensemble):
        """Test ensemble diversity calculations."""
        metrics = test_ensemble.calculate_diversity_metrics()
        
        required_keys = ["mean_rmsd", "max_rmsd", "diversity_index"]
        for key in required_keys:
            assert key in metrics
            assert isinstance(metrics[key], float)
            assert metrics[key] >= 0

    def test_boltzmann_weights(self, test_ensemble):
        """Test Boltzmann weight calculation."""
        weights = test_ensemble.get_boltzmann_weights()
        
        assert weights.shape == (5,)
        assert np.isclose(np.sum(weights), 1.0)
        assert np.all(weights >= 0)

    def test_ensemble_validation(self):
        """Test ensemble validation."""
        coords1 = np.random.randn(50, 3)
        coords2 = np.random.randn(40, 3)  # Different size
        
        conformers = [
            Conformer(id="c1", coordinates=coords1),
            Conformer(id="c2", coordinates=coords2),
        ]
        
        # Should raise error due to inconsistent sizes
        with pytest.raises(ValueError, match="inconsistent"):
            Ensemble(
                protein_id="TEST",
                conformers=conformers,
                method="test"
            )


class TestFeatureMatrix:
    """Test FeatureMatrix data structure."""

    def test_feature_matrix_creation(self, test_features):
        """Test creating a feature matrix."""
        assert test_features.get_shape() == (10, 23)
        assert test_features.get_n_samples() == 10
        assert test_features.get_n_features() == 23

    def test_feature_statistics(self, test_features):
        """Test feature statistics calculation."""
        stats = test_features.get_feature_statistics()
        
        required_keys = ["mean", "std", "min", "max", "median"]
        for key in required_keys:
            assert key in stats
            assert stats[key].shape == (23,)

    def test_feature_normalization(self, test_features):
        """Test feature normalization."""
        normalized = test_features.normalize_features(method="standard")
        
        assert normalized.matrix.shape == test_features.matrix.shape
        assert normalized.normalization_params is not None
        
        # Check if standardized (mean ≈ 0, std ≈ 1)
        means = np.mean(normalized.matrix, axis=0)
        stds = np.std(normalized.matrix, axis=0)
        
        assert np.allclose(means, 0, atol=1e-10)
        assert np.allclose(stds, 1, atol=1e-10)

    def test_quality_report(self, test_features):
        """Test feature quality report."""
        report = test_features.get_quality_report()
        
        required_keys = ["shape", "n_samples", "n_features", "statistics", "quality_issues"]
        for key in required_keys:
            assert key in report


class TestPredictions:
    """Test prediction data structures."""

    def test_allosteric_site_creation(self):
        """Test creating an allosteric site."""
        site = AllostericSite(
            site_id="site_001",
            residue_ids=[10, 11, 12, 13],
            probability=0.85,
            confidence_interval=(0.75, 0.95)
        )
        
        assert site.site_id == "site_001"
        assert len(site.residue_ids) == 4
        assert site.probability == 0.85
        assert site.get_site_size() == 4
        assert site.is_high_confidence(threshold=0.8)

    def test_prediction_result(self):
        """Test prediction result."""
        sites = [
            AllostericSite(
                site_id="site_001",
                residue_ids=[10, 11],
                probability=0.9
            ),
            AllostericSite(
                site_id="site_002",
                residue_ids=[20, 21],
                probability=0.7
            ),
        ]
        
        result = PredictionResult(
            protein_id="TEST",
            site_predictions=sites,
            is_calibrated=True,
            pipeline_mode="lite"
        )
        
        assert result.get_n_predictions() == 2
        assert len(result.get_top_sites(1)) == 1
        assert result.get_top_sites(1)[0].probability == 0.9

    def test_ranking_metrics(self):
        """Test ranking metrics calculation."""
        sites = [
            AllostericSite(
                site_id="site_001",
                residue_ids=[10, 11, 12],
                probability=0.9
            ),
            AllostericSite(
                site_id="site_002",
                residue_ids=[20, 21, 22],
                probability=0.7
            ),
        ]
        
        result = PredictionResult(
            protein_id="TEST",
            site_predictions=sites,
            is_calibrated=True,
            pipeline_mode="lite"
        )
        
        # Test against known true sites
        true_sites = [10, 11, 15, 16]  # Partial overlap
        metrics = result.calculate_ranking_metrics(true_sites)
        
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1