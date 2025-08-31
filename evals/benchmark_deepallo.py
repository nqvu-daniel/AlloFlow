"""Benchmark suite for AlloFlow vs DeepAllo comparison."""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from ..alloflow.pipeline.lite_pipeline import LitePipeline
from ..alloflow.pipeline.deepallo_compat_pipeline import DeepAlloCompatPipeline
from ..alloflow.utils.validation import create_protein_from_pdb
from ..config.settings import AlloFlowSettings


class DeepAlloBenchmark:
    """Benchmark suite for comparing AlloFlow with DeepAllo."""
    
    def __init__(
        self,
        output_dir: str = "benchmark_results",
        log_level: str = "INFO"
    ):
        """Initialize benchmark suite.
        
        Args:
            output_dir: Directory to save benchmark results
            log_level: Logging level
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Set up logging
        logging.basicConfig(
            level=getattr(logging, log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Benchmark results storage
        self.results: Dict[str, Any] = {
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "benchmark_version": "1.0",
            },
            "proteins": {},
            "summary": {}
        }

    async def run_full_benchmark(
        self,
        protein_files: List[str],
        ground_truth_file: Optional[str] = None,
        n_runs: int = 3
    ) -> Dict[str, Any]:
        """Run complete benchmark comparing AlloFlow-Lite vs DeepAllo compatibility mode.
        
        Args:
            protein_files: List of PDB file paths
            ground_truth_file: Optional ground truth annotations file
            n_runs: Number of runs per protein for averaging
            
        Returns:
            Comprehensive benchmark results
        """
        
        self.logger.info(f"Starting benchmark with {len(protein_files)} proteins")
        
        # Load ground truth if provided
        ground_truth = self._load_ground_truth(ground_truth_file) if ground_truth_file else {}
        
        for protein_file in protein_files:
            protein_id = Path(protein_file).stem
            self.logger.info(f"Benchmarking protein {protein_id}")
            
            # Run multiple iterations for statistical significance
            protein_results = []
            for run_idx in range(n_runs):
                self.logger.info(f"  Run {run_idx + 1}/{n_runs}")
                
                # Run AlloFlow-Lite
                lite_results = await self._run_alloflow_lite(protein_file)
                
                # Run DeepAllo Compatibility Mode
                deepallo_results = await self._run_deepallo_compat(protein_file)
                
                # Compare results
                comparison = self._compare_predictions(
                    lite_results, deepallo_results, ground_truth.get(protein_id)
                )
                
                protein_results.append({
                    "run": run_idx + 1,
                    "lite": lite_results,
                    "deepallo_compat": deepallo_results,
                    "comparison": comparison
                })
            
            # Aggregate results for this protein
            self.results["proteins"][protein_id] = self._aggregate_protein_results(protein_results)
        
        # Generate summary statistics
        self.results["summary"] = self._generate_summary()
        
        # Save results
        await self._save_results()
        
        return self.results

    async def _run_alloflow_lite(self, protein_file: str) -> Dict[str, Any]:
        """Run AlloFlow-Lite pipeline."""
        
        start_time = time.time()
        
        try:
            # Load configuration
            settings = AlloFlowSettings.load_from_yaml("config/lite_config.yaml")
            
            # Create protein
            protein = create_protein_from_pdb(protein_file)
            
            # Initialize pipeline
            pipeline = LitePipeline(settings.dict())
            
            # Run prediction
            results = await pipeline.predict(protein)
            
            runtime = time.time() - start_time
            
            # Extract results
            predictions = [
                {
                    "site_id": site.site_id,
                    "probability": site.probability,
                    "residue_ids": site.residue_ids,
                    "confidence_interval": site.confidence_interval
                }
                for site in results.site_predictions
            ]
            
            return {
                "success": True,
                "runtime_seconds": runtime,
                "n_predictions": len(predictions),
                "predictions": predictions,
                "is_calibrated": results.is_calibrated,
                "calibration_metrics": results.calibration_metrics,
                "model_info": results.model_info,
                "feature_info": results.feature_info
            }
            
        except Exception as e:
            self.logger.error(f"AlloFlow-Lite failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "runtime_seconds": time.time() - start_time
            }

    async def _run_deepallo_compat(self, protein_file: str) -> Dict[str, Any]:
        """Run DeepAllo compatibility mode."""
        
        start_time = time.time()
        
        try:
            # Load compatibility configuration
            settings = AlloFlowSettings.load_from_yaml("config/deepallo_compat_config.yaml")
            
            # Create protein
            protein = create_protein_from_pdb(protein_file)
            
            # Initialize DeepAllo compatibility pipeline
            pipeline = DeepAlloCompatPipeline(settings.dict())
            
            # Run prediction
            results = await pipeline.predict(protein)
            
            runtime = time.time() - start_time
            
            # Extract results (top 3 like original DeepAllo)
            predictions = [
                {
                    "site_id": site.site_id,
                    "probability": site.probability,
                    "residue_ids": site.residue_ids,
                }
                for site in results.site_predictions[:3]  # Top 3 only
            ]
            
            return {
                "success": True,
                "runtime_seconds": runtime,
                "n_predictions": len(predictions),
                "predictions": predictions,
                "top_3_only": True,
                "compatibility_mode": True,
                "model_info": results.model_info,
                "feature_info": results.feature_info
            }
            
        except Exception as e:
            self.logger.error(f"DeepAllo compatibility mode failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "runtime_seconds": time.time() - start_time
            }

    def _compare_predictions(
        self,
        lite_results: Dict[str, Any],
        deepallo_results: Dict[str, Any],
        ground_truth: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Compare predictions between modes."""
        
        comparison = {
            "runtime_speedup": None,
            "prediction_overlap": None,
            "probability_correlation": None,
            "ground_truth_metrics": None
        }
        
        # Runtime comparison
        if lite_results.get("success") and deepallo_results.get("success"):
            lite_time = lite_results["runtime_seconds"]
            deepallo_time = deepallo_results["runtime_seconds"]
            comparison["runtime_speedup"] = lite_time / deepallo_time if deepallo_time > 0 else None
        
        # Prediction overlap (how many sites are predicted by both)
        if (lite_results.get("success") and deepallo_results.get("success") 
            and lite_results["predictions"] and deepallo_results["predictions"]):
            
            lite_sites = set(pred["site_id"] for pred in lite_results["predictions"][:3])  # Compare top 3
            deepallo_sites = set(pred["site_id"] for pred in deepallo_results["predictions"])
            
            overlap = len(lite_sites.intersection(deepallo_sites))
            total_unique = len(lite_sites.union(deepallo_sites))
            comparison["prediction_overlap"] = overlap / total_unique if total_unique > 0 else 0
            
            # Probability correlation for overlapping sites
            lite_probs = {pred["site_id"]: pred["probability"] for pred in lite_results["predictions"][:3]}
            deepallo_probs = {pred["site_id"]: pred["probability"] for pred in deepallo_results["predictions"]}
            
            overlapping_sites = lite_sites.intersection(deepallo_sites)
            if len(overlapping_sites) > 1:
                lite_overlap_probs = [lite_probs[site] for site in overlapping_sites]
                deepallo_overlap_probs = [deepallo_probs[site] for site in overlapping_sites]
                
                correlation = np.corrcoef(lite_overlap_probs, deepallo_overlap_probs)[0, 1]
                comparison["probability_correlation"] = float(correlation) if not np.isnan(correlation) else None
        
        # Ground truth comparison
        if ground_truth:
            comparison["ground_truth_metrics"] = self._calculate_ground_truth_metrics(
                lite_results, deepallo_results, ground_truth
            )
        
        return comparison

    def _calculate_ground_truth_metrics(
        self,
        lite_results: Dict[str, Any],
        deepallo_results: Dict[str, Any],
        ground_truth: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate performance metrics against ground truth."""
        
        gt_sites = set(ground_truth.get("allosteric_sites", []))
        
        metrics = {}
        
        # AlloFlow-Lite metrics
        if lite_results.get("success") and lite_results["predictions"]:
            lite_pred_sites = set()
            for pred in lite_results["predictions"]:
                lite_pred_sites.update(pred["residue_ids"])
            
            lite_tp = len(lite_pred_sites.intersection(gt_sites))
            lite_fp = len(lite_pred_sites - gt_sites)
            lite_fn = len(gt_sites - lite_pred_sites)
            
            lite_precision = lite_tp / (lite_tp + lite_fp) if (lite_tp + lite_fp) > 0 else 0
            lite_recall = lite_tp / (lite_tp + lite_fn) if (lite_tp + lite_fn) > 0 else 0
            lite_f1 = 2 * lite_precision * lite_recall / (lite_precision + lite_recall) if (lite_precision + lite_recall) > 0 else 0
            
            metrics["lite"] = {
                "precision": lite_precision,
                "recall": lite_recall,
                "f1_score": lite_f1,
                "true_positives": lite_tp,
                "false_positives": lite_fp,
                "false_negatives": lite_fn
            }
        
        # DeepAllo compatibility metrics
        if deepallo_results.get("success") and deepallo_results["predictions"]:
            deepallo_pred_sites = set()
            for pred in deepallo_results["predictions"]:
                deepallo_pred_sites.update(pred["residue_ids"])
            
            deepallo_tp = len(deepallo_pred_sites.intersection(gt_sites))
            deepallo_fp = len(deepallo_pred_sites - gt_sites)
            deepallo_fn = len(gt_sites - deepallo_pred_sites)
            
            deepallo_precision = deepallo_tp / (deepallo_tp + deepallo_fp) if (deepallo_tp + deepallo_fp) > 0 else 0
            deepallo_recall = deepallo_tp / (deepallo_tp + deepallo_fn) if (deepallo_tp + deepallo_fn) > 0 else 0
            deepallo_f1 = 2 * deepallo_precision * deepallo_recall / (deepallo_precision + deepallo_recall) if (deepallo_precision + deepallo_recall) > 0 else 0
            
            metrics["deepallo_compat"] = {
                "precision": deepallo_precision,
                "recall": deepallo_recall,
                "f1_score": deepallo_f1,
                "true_positives": deepallo_tp,
                "false_positives": deepallo_fp,
                "false_negatives": deepallo_fn
            }
        
        return metrics

    def _aggregate_protein_results(self, protein_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate results across multiple runs for a protein."""
        
        # Extract runtime statistics
        lite_runtimes = [r["lite"]["runtime_seconds"] for r in protein_results if r["lite"]["success"]]
        deepallo_runtimes = [r["deepallo_compat"]["runtime_seconds"] for r in protein_results if r["deepallo_compat"]["success"]]
        
        speedups = [r["comparison"]["runtime_speedup"] for r in protein_results if r["comparison"]["runtime_speedup"]]
        overlaps = [r["comparison"]["prediction_overlap"] for r in protein_results if r["comparison"]["prediction_overlap"]]
        
        aggregated = {
            "n_runs": len(protein_results),
            "success_rate": {
                "lite": sum(1 for r in protein_results if r["lite"]["success"]) / len(protein_results),
                "deepallo_compat": sum(1 for r in protein_results if r["deepallo_compat"]["success"]) / len(protein_results)
            },
            "runtime_stats": {
                "lite_mean": np.mean(lite_runtimes) if lite_runtimes else None,
                "lite_std": np.std(lite_runtimes) if lite_runtimes else None,
                "deepallo_mean": np.mean(deepallo_runtimes) if deepallo_runtimes else None,
                "deepallo_std": np.std(deepallo_runtimes) if deepallo_runtimes else None,
                "speedup_mean": np.mean(speedups) if speedups else None,
                "speedup_std": np.std(speedups) if speedups else None,
            },
            "prediction_overlap": {
                "mean": np.mean(overlaps) if overlaps else None,
                "std": np.std(overlaps) if overlaps else None,
            }
        }
        
        # Add ground truth metrics if available
        gt_metrics = [r["comparison"]["ground_truth_metrics"] for r in protein_results 
                     if r["comparison"]["ground_truth_metrics"]]
        
        if gt_metrics:
            # Aggregate F1 scores
            lite_f1s = [m["lite"]["f1_score"] for m in gt_metrics if "lite" in m]
            deepallo_f1s = [m["deepallo_compat"]["f1_score"] for m in gt_metrics if "deepallo_compat" in m]
            
            if lite_f1s or deepallo_f1s:
                aggregated["ground_truth_performance"] = {
                    "lite_f1_mean": np.mean(lite_f1s) if lite_f1s else None,
                    "lite_f1_std": np.std(lite_f1s) if lite_f1s else None,
                    "deepallo_f1_mean": np.mean(deepallo_f1s) if deepallo_f1s else None,
                    "deepallo_f1_std": np.std(deepallo_f1s) if deepallo_f1s else None,
                }
        
        return aggregated

    def _generate_summary(self) -> Dict[str, Any]:
        """Generate overall benchmark summary."""
        
        protein_results = list(self.results["proteins"].values())
        
        if not protein_results:
            return {"error": "No successful protein results"}
        
        # Overall success rates
        lite_success_rates = [p["success_rate"]["lite"] for p in protein_results]
        deepallo_success_rates = [p["success_rate"]["deepallo_compat"] for p in protein_results]
        
        # Runtime statistics
        lite_means = [p["runtime_stats"]["lite_mean"] for p in protein_results if p["runtime_stats"]["lite_mean"]]
        deepallo_means = [p["runtime_stats"]["deepallo_mean"] for p in protein_results if p["runtime_stats"]["deepallo_mean"]]
        speedup_means = [p["runtime_stats"]["speedup_mean"] for p in protein_results if p["runtime_stats"]["speedup_mean"]]
        
        # Prediction overlap
        overlap_means = [p["prediction_overlap"]["mean"] for p in protein_results if p["prediction_overlap"]["mean"]]
        
        summary = {
            "n_proteins": len(protein_results),
            "overall_success_rate": {
                "lite": np.mean(lite_success_rates),
                "deepallo_compat": np.mean(deepallo_success_rates)
            },
            "runtime_performance": {
                "lite_mean_seconds": np.mean(lite_means) if lite_means else None,
                "deepallo_mean_seconds": np.mean(deepallo_means) if deepallo_means else None,
                "average_speedup": np.mean(speedup_means) if speedup_means else None,
                "speedup_interpretation": self._interpret_speedup(np.mean(speedup_means)) if speedup_means else None
            },
            "prediction_similarity": {
                "average_overlap": np.mean(overlap_means) if overlap_means else None,
                "overlap_interpretation": self._interpret_overlap(np.mean(overlap_means)) if overlap_means else None
            }
        }
        
        # Add ground truth summary if available
        gt_performances = [p.get("ground_truth_performance") for p in protein_results if p.get("ground_truth_performance")]
        if gt_performances:
            lite_f1_means = [p["lite_f1_mean"] for p in gt_performances if p["lite_f1_mean"]]
            deepallo_f1_means = [p["deepallo_f1_mean"] for p in gt_performances if p["deepallo_f1_mean"]]
            
            if lite_f1_means or deepallo_f1_means:
                summary["ground_truth_summary"] = {
                    "lite_average_f1": np.mean(lite_f1_means) if lite_f1_means else None,
                    "deepallo_average_f1": np.mean(deepallo_f1_means) if deepallo_f1_means else None,
                    "f1_difference": (np.mean(lite_f1_means) - np.mean(deepallo_f1_means)) if lite_f1_means and deepallo_f1_means else None
                }
        
        return summary

    def _load_ground_truth(self, ground_truth_file: str) -> Dict[str, Any]:
        """Load ground truth annotations."""
        
        try:
            with open(ground_truth_file, 'r') as f:
                if ground_truth_file.endswith('.json'):
                    return json.load(f)
                else:
                    # Assume CSV format
                    df = pd.read_csv(ground_truth_file)
                    # Convert to expected format
                    ground_truth = {}
                    for _, row in df.iterrows():
                        protein_id = row['protein_id']
                        if protein_id not in ground_truth:
                            ground_truth[protein_id] = {"allosteric_sites": []}
                        ground_truth[protein_id]["allosteric_sites"].extend(
                            [int(x) for x in str(row['allosteric_residues']).split(',') if x.strip()]
                        )
                    return ground_truth
        except Exception as e:
            self.logger.error(f"Failed to load ground truth: {e}")
            return {}

    def _interpret_speedup(self, speedup: float) -> str:
        """Interpret speedup factor."""
        if speedup > 2:
            return "AlloFlow-Lite is significantly slower (ensemble generation overhead)"
        elif speedup > 1.2:
            return "AlloFlow-Lite is moderately slower"
        elif speedup < 0.8:
            return "DeepAllo compatibility mode is slower"
        else:
            return "Similar runtime performance"

    def _interpret_overlap(self, overlap: float) -> str:
        """Interpret prediction overlap."""
        if overlap > 0.8:
            return "Very high agreement between methods"
        elif overlap > 0.6:
            return "Good agreement between methods"
        elif overlap > 0.4:
            return "Moderate agreement between methods"
        else:
            return "Low agreement - methods find different sites"

    async def _save_results(self) -> None:
        """Save benchmark results to files."""
        
        # Save JSON results
        json_file = self.output_dir / f"benchmark_results_{int(time.time())}.json"
        with open(json_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # Save summary CSV
        summary_file = self.output_dir / f"benchmark_summary_{int(time.time())}.csv"
        summary_data = []
        
        for protein_id, results in self.results["proteins"].items():
            summary_data.append({
                "protein_id": protein_id,
                "lite_success_rate": results["success_rate"]["lite"],
                "deepallo_success_rate": results["success_rate"]["deepallo_compat"],
                "lite_runtime_mean": results["runtime_stats"]["lite_mean"],
                "deepallo_runtime_mean": results["runtime_stats"]["deepallo_mean"],
                "speedup_factor": results["runtime_stats"]["speedup_mean"],
                "prediction_overlap": results["prediction_overlap"]["mean"]
            })
        
        pd.DataFrame(summary_data).to_csv(summary_file, index=False)
        
        self.logger.info(f"Results saved to {json_file} and {summary_file}")


async def main():
    """Example usage of benchmark suite."""
    
    benchmark = DeepAlloBenchmark()
    
    # Example proteins (these would be real PDB files)
    protein_files = [
        "examples/1atp.pdb",  # ATP synthase
        "examples/2src.pdb",  # Src kinase
        "examples/3bcr.pdb",  # BCR-ABL
    ]
    
    # Run benchmark
    results = await benchmark.run_full_benchmark(
        protein_files=protein_files,
        ground_truth_file="datasets/allosteric_sites_gt.csv",
        n_runs=3
    )
    
    print("\n=== Benchmark Summary ===")
    print(f"Tested {results['summary']['n_proteins']} proteins")
    print(f"AlloFlow-Lite success rate: {results['summary']['overall_success_rate']['lite']:.1%}")
    print(f"DeepAllo compatibility success rate: {results['summary']['overall_success_rate']['deepallo_compat']:.1%}")
    
    if results['summary']['runtime_performance']['average_speedup']:
        print(f"Runtime speedup factor: {results['summary']['runtime_performance']['average_speedup']:.1f}x")
        print(f"Interpretation: {results['summary']['runtime_performance']['speedup_interpretation']}")
    
    if results['summary']['prediction_similarity']['average_overlap']:
        print(f"Prediction overlap: {results['summary']['prediction_similarity']['average_overlap']:.1%}")
        print(f"Interpretation: {results['summary']['prediction_similarity']['overlap_interpretation']}")


if __name__ == "__main__":
    asyncio.run(main())