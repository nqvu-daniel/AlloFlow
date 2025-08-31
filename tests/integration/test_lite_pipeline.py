"""Integration tests for Lite pipeline."""

import pytest

from alloflow.pipeline.lite_pipeline import LitePipeline
from alloflow.utils.validation import create_protein_from_pdb


@pytest.mark.integration
@pytest.mark.asyncio
class TestLitePipelineIntegration:
    """Test end-to-end Lite pipeline functionality."""

    async def test_pipeline_creation(self, config_lite):
        """Test pipeline creation with configuration."""
        pipeline = LitePipeline(config_lite)
        
        assert pipeline.mode == "lite"
        assert pipeline.max_runtime == config_lite["max_runtime"]

    async def test_configuration_validation(self, config_lite):
        """Test configuration validation."""
        pipeline = LitePipeline(config_lite)
        
        is_valid = await pipeline.validate_configuration()
        assert is_valid

    async def test_performance_estimation(self, config_lite, small_protein):
        """Test performance estimation."""
        pipeline = LitePipeline(config_lite)
        
        estimate = await pipeline.get_performance_estimate(small_protein)
        
        required_keys = ["estimated_runtime_seconds", "ensemble_time", 
                        "feature_time", "prediction_time", "probability_success"]
        for key in required_keys:
            assert key in estimate
            assert isinstance(estimate[key], float)
            assert estimate[key] >= 0

    async def test_memory_estimation(self, config_lite, small_protein):
        """Test memory usage estimation."""
        pipeline = LitePipeline(config_lite)
        
        memory = pipeline.estimate_memory_usage(small_protein)
        
        required_keys = ["total_mb", "ensemble_mb", "features_mb", "model_mb"]
        for key in required_keys:
            assert key in memory
            assert isinstance(memory[key], float)
            assert memory[key] >= 0

    async def test_protein_size_validation(self, config_lite):
        """Test supported protein size validation."""
        pipeline = LitePipeline(config_lite)
        
        min_size, max_size = pipeline.get_supported_protein_sizes()
        assert isinstance(min_size, int)
        assert isinstance(max_size, int)
        assert min_size < max_size

    @pytest.mark.slow
    async def test_cleanup(self, config_lite):
        """Test pipeline cleanup."""
        pipeline = LitePipeline(config_lite)
        
        # Should not raise exception
        await pipeline.cleanup()


@pytest.mark.integration
def test_pdb_file_processing(sample_pdb_file):
    """Test PDB file processing."""
    
    protein = create_protein_from_pdb(str(sample_pdb_file))
    
    assert protein.pdb_id == "test"
    assert len(protein.sequence) == 5  # 5 residues in sample
    assert protein.structure.shape == (5, 3)
    assert protein.sequence == "ARNDC"  # Expected sequence from sample