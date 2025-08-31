#!/usr/bin/env python3
"""Example demonstrating AlloFlow vs DeepAllo comparison capabilities."""

import asyncio
import logging
from pathlib import Path

from alloflow.pipeline.lite_pipeline import LitePipeline
from alloflow.pipeline.deepallo_compat_pipeline import DeepAlloCompatPipeline
from alloflow.utils.validation import create_protein_from_pdb
from config.settings import AlloFlowSettings


async def compare_alloflow_vs_deepallo(protein_file: str):
    """Compare AlloFlow-Lite with DeepAllo compatibility mode."""
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info(f"Comparing AlloFlow vs DeepAllo on {protein_file}")
    
    # Load protein
    protein = create_protein_from_pdb(protein_file)
    logger.info(f"Loaded protein {protein.pdb_id} with {len(protein.sequence)} residues")
    
    # Run AlloFlow-Lite with DeepAllo weights
    logger.info("\n=== Running AlloFlow-Lite (with DeepAllo weights) ===")
    lite_config = AlloFlowSettings.load_from_yaml("config/lite_config.yaml")
    lite_pipeline = LitePipeline(lite_config.dict())
    
    lite_result = await lite_pipeline.predict(protein)
    
    logger.info(f"AlloFlow-Lite Results:")
    logger.info(f"  Runtime: {lite_result.runtime_seconds:.1f} seconds")
    logger.info(f"  Predicted sites: {len(lite_result.site_predictions)}")
    logger.info(f"  Calibrated: {lite_result.is_calibrated}")
    logger.info(f"  Features used: {lite_result.feature_info['n_features']}")
    
    print("  Top 5 sites:")
    for i, site in enumerate(lite_result.get_top_sites(5)):
        print(f"    {i+1}. Site {site.site_id}: {site.probability:.3f} confidence")
    
    # Run DeepAllo compatibility mode
    logger.info("\n=== Running DeepAllo Compatibility Mode ===")
    deepallo_config = AlloFlowSettings.load_from_yaml("config/deepallo_compat_config.yaml")
    deepallo_pipeline = DeepAlloCompatPipeline(deepallo_config.dict())
    
    deepallo_result = await deepallo_pipeline.predict(protein)
    
    logger.info(f"DeepAllo Compatibility Results:")
    logger.info(f"  Runtime: {deepallo_result.runtime_seconds:.1f} seconds")
    logger.info(f"  Predicted sites: {len(deepallo_result.site_predictions)} (top 3 only)")
    logger.info(f"  Features used: {deepallo_result.feature_info['n_features']}")
    
    print("  Top 3 sites (DeepAllo style):")
    for i, site in enumerate(deepallo_result.site_predictions):
        print(f"    {i+1}. Site {site.site_id}: {site.probability:.3f} confidence")
    
    # Compare results
    logger.info("\n=== Comparison ===")
    speedup = lite_result.runtime_seconds / deepallo_result.runtime_seconds
    logger.info(f"Runtime: AlloFlow {lite_result.runtime_seconds:.1f}s vs DeepAllo {deepallo_result.runtime_seconds:.1f}s (speedup: {speedup:.1f}x)")
    
    # Check overlap in top 3 predictions
    lite_top3 = set(site.site_id for site in lite_result.get_top_sites(3))
    deepallo_top3 = set(site.site_id for site in deepallo_result.site_predictions)
    
    overlap = len(lite_top3.intersection(deepallo_top3))
    logger.info(f"Prediction overlap: {overlap}/3 sites match in top 3")
    
    if overlap > 0:
        logger.info(f"Matching sites: {lite_top3.intersection(deepallo_top3)}")
    
    # Feature comparison
    lite_features = lite_result.feature_info['n_features']
    deepallo_features = deepallo_result.feature_info['n_features']
    logger.info(f"Feature dimensions: AlloFlow {lite_features}D vs DeepAllo {deepallo_features}D")
    
    # Cleanup
    await lite_pipeline.cleanup()
    await deepallo_pipeline.cleanup()
    
    return {
        "alloflow_lite": lite_result,
        "deepallo_compat": deepallo_result,
        "speedup": speedup,
        "overlap": overlap,
    }


async def demonstrate_weight_loading():
    """Demonstrate different DeepAllo weight loading options."""
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("\n=== DeepAllo Weight Loading Demo ===")
    
    from alloflow.features.protbert import ProtBERTExtractor
    
    # Option 1: Use DeepAllo weights (default)
    logger.info("1. Loading with DeepAllo weights (default)...")
    extractor1 = ProtBERTExtractor()
    # This will automatically use DeepAllo weights
    
    # Option 2: Explicitly specify DeepAllo model
    logger.info("2. Explicitly specifying DeepAllo model...")
    extractor2 = ProtBERTExtractor(
        use_deepallo_weights=True,
        deepallo_checkpoint="cosbi-ku/deepallo-mtl"
    )
    
    # Option 3: Use base ProtBERT (no DeepAllo)
    logger.info("3. Using base ProtBERT only...")
    extractor3 = ProtBERTExtractor(use_deepallo_weights=False)
    
    # Create dummy ensemble for testing
    from alloflow.core.ensemble import Ensemble, Conformer
    import numpy as np
    
    dummy_coords = np.random.rand(100, 3)  # 100 atoms
    conformer = Conformer("test", dummy_coords, 0.0, {})
    ensemble = Ensemble("test_protein", [conformer], "test", {}, {"sequence": "MKLLVG" * 10})
    
    # Test feature extraction with different weight configurations
    try:
        logger.info("Testing DeepAllo weight extraction...")
        await extractor1._initialize_model()
        features1 = await extractor1.extract_features(ensemble)
        logger.info(f"✅ DeepAllo weights: {features1.get_n_features()}D features extracted")
        await extractor1.cleanup()
        
        logger.info("Testing base ProtBERT extraction...")
        await extractor3._initialize_model()
        features3 = await extractor3.extract_features(ensemble)
        logger.info(f"✅ Base ProtBERT: {features3.get_n_features()}D features extracted")
        await extractor3.cleanup()
        
        # Compare feature quality (basic check)
        logger.info(f"Feature comparison: DeepAllo vs Base ProtBERT shapes match: {features1.matrix.shape == features3.matrix.shape}")
        
    except Exception as e:
        logger.error(f"Weight loading demo failed: {e}")


async def run_benchmark_example():
    """Run a small benchmark example."""
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("\n=== Running Benchmark Example ===")
    
    # This would run a real benchmark if protein files exist
    example_proteins = [
        "examples/1atp.pdb",
        "examples/2src.pdb", 
        "examples/3bcr.pdb"
    ]
    
    # Check if example files exist
    existing_proteins = [p for p in example_proteins if Path(p).exists()]
    
    if existing_proteins:
        from evals.benchmark_deepallo import DeepAlloBenchmark
        
        benchmark = DeepAlloBenchmark(output_dir="benchmark_results_example")
        
        logger.info(f"Running benchmark on {len(existing_proteins)} proteins")
        results = await benchmark.run_full_benchmark(
            protein_files=existing_proteins,
            n_runs=1  # Quick run
        )
        
        logger.info("Benchmark completed!")
        logger.info(f"Results summary: {results['summary']}")
        
    else:
        logger.info("No example protein files found. Benchmark demo skipped.")
        logger.info("To run benchmark, add PDB files to examples/ directory")


async def main():
    """Main demo function."""
    
    print("🧬 AlloFlow vs DeepAllo Comparison Demo")
    print("=" * 50)
    
    # Demo 1: Weight loading options
    await demonstrate_weight_loading()
    
    # Demo 2: Comparison (if protein file exists)
    example_protein = "examples/protein.pdb"
    if Path(example_protein).exists():
        await compare_alloflow_vs_deepallo(example_protein)
    else:
        print(f"\n⚠️  Example protein file {example_protein} not found.")
        print("To run comparison demo, add a PDB file to examples/protein.pdb")
    
    # Demo 3: Benchmark example
    await run_benchmark_example()
    
    print("\n✅ Demo completed!")
    print("\nNext steps:")
    print("1. Add real protein PDB files to examples/ directory")
    print("2. Run: python examples/deepallo_comparison_example.py")
    print("3. Use CLI: alloflow predict protein.pdb --mode deepallo_compat")
    print("4. Compare with: alloflow predict protein.pdb --mode lite")


if __name__ == "__main__":
    asyncio.run(main())