"""FPocket-based geometric feature extraction."""

import asyncio
import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.ensemble import Ensemble
from ..core.exceptions import FeatureExtractionError
from ..core.features import FeatureMatrix
from .base_extractor import BaseFeatureExtractor


class FPocketExtractor(BaseFeatureExtractor):
    """Extract geometric pocket features using FPocket."""

    def __init__(
        self,
        min_radius: float = 3.0,
        max_radius: float = 6.0,
        min_alpha_sphere_radius: float = 3.0,
        max_alpha_sphere_radius: float = 6.0,
        alpha_sphere_density: float = 0.0,
        **kwargs: Any,
    ):
        """Initialize FPocket extractor.
        
        Args:
            min_radius: Minimum pocket radius (Å)
            max_radius: Maximum pocket radius (Å)  
            min_alpha_sphere_radius: Minimum alpha sphere radius (Å)
            max_alpha_sphere_radius: Maximum alpha sphere radius (Å)
            alpha_sphere_density: Alpha sphere density threshold
        """
        super().__init__("fpocket", **kwargs)
        
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.min_alpha_sphere_radius = min_alpha_sphere_radius
        self.max_alpha_sphere_radius = max_alpha_sphere_radius
        self.alpha_sphere_density = alpha_sphere_density
        
        # Check if fpocket is available
        if not self._check_fpocket_available():
            raise FeatureExtractionError("FPocket not found in PATH")

    async def extract_features(
        self, ensemble: Ensemble, **kwargs: Any
    ) -> FeatureMatrix:
        """Extract FPocket features from ensemble."""
        
        self.logger.info(f"Extracting FPocket features from {len(ensemble.conformers)} conformers")
        
        try:
            # Run FPocket on each conformer
            pocket_data = await self._run_fpocket_on_ensemble(ensemble)
            
            # Match pockets across conformers
            pocket_clusters = self._cluster_pockets_across_conformers(pocket_data)
            
            # Extract features for each pocket cluster
            feature_matrix = self._extract_pocket_features(pocket_clusters)
            
            return FeatureMatrix(
                matrix=feature_matrix,
                feature_names=self.get_feature_names(),
                extractor_info=[{
                    "name": self.name,
                    "dimension": self.feature_dimension,
                    "start_idx": 0,
                    "end_idx": self.feature_dimension,
                }],
                ensemble_id=ensemble.protein_id,
                n_pockets=feature_matrix.shape[0],
                metadata={
                    "extractor": "FPocketExtractor",
                    "fpocket_params": self.config,
                },
            )
            
        except Exception as e:
            raise FeatureExtractionError(f"FPocket feature extraction failed: {e}") from e

    async def _run_fpocket_on_ensemble(self, ensemble: Ensemble) -> List[Dict[str, Any]]:
        """Run FPocket on each conformer in ensemble."""
        
        pocket_data = []
        
        # Process conformers in parallel with limited concurrency
        semaphore = asyncio.Semaphore(4)  # Limit concurrent FPocket runs
        
        async def process_conformer(conformer):
            async with semaphore:
                return await self._run_fpocket_on_conformer(conformer)
        
        tasks = [process_conformer(conf) for conf in ensemble.conformers]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out failed results
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self.logger.warning(f"FPocket failed for conformer {i}: {result}")
            else:
                pocket_data.extend(result)
        
        return pocket_data

    async def _run_fpocket_on_conformer(self, conformer) -> List[Dict[str, Any]]:
        """Run FPocket on single conformer."""
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            
            # Write conformer to PDB file
            pdb_file = tmp_path / f"{conformer.id}.pdb"
            self._write_conformer_to_pdb(conformer, pdb_file)
            
            # Run FPocket
            output_dir = tmp_path / "fpocket_output"
            await self._run_fpocket_command(pdb_file, output_dir)
            
            # Parse FPocket output
            return self._parse_fpocket_output(output_dir, conformer.id)

    async def _run_fpocket_command(self, pdb_file: Path, output_dir: Path) -> None:
        """Run FPocket command."""
        
        cmd = [
            "fpocket",
            "-f", str(pdb_file),
            "-o", str(output_dir),
            "-m", str(self.min_radius),
            "-M", str(self.max_radius),
            "-i", str(self.min_alpha_sphere_radius),
            "-I", str(self.max_alpha_sphere_radius),
            "-D", str(self.alpha_sphere_density),
        ]
        
        def _run():
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60  # 1 minute timeout
            )
            if result.returncode != 0:
                raise RuntimeError(f"FPocket failed: {result.stderr}")
            return result
        
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _run)

    def _write_conformer_to_pdb(self, conformer, pdb_file: Path) -> None:
        """Write conformer coordinates to PDB file."""
        
        with open(pdb_file, 'w') as f:
            for i, coord in enumerate(conformer.coordinates):
                f.write(
                    f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    "
                    f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}"
                    f"  1.00 20.00           C  \n"
                )
            f.write("END\n")

    def _parse_fpocket_output(self, output_dir: Path, conformer_id: str) -> List[Dict[str, Any]]:
        """Parse FPocket output files."""
        
        pockets = []
        
        # Look for pocket files
        pocket_files = list(output_dir.glob("*_out/*_pocket*.pqr"))
        info_file = output_dir / f"{conformer_id}_out" / f"{conformer_id}_info.txt"
        
        # Parse info file for pocket properties
        pocket_info = {}
        if info_file.exists():
            pocket_info = self._parse_fpocket_info_file(info_file)
        
        for pocket_file in pocket_files:
            try:
                pocket_id = self._extract_pocket_id_from_filename(pocket_file.name)
                pocket_coords = self._parse_pocket_coordinates(pocket_file)
                
                pocket_data = {
                    "conformer_id": conformer_id,
                    "pocket_id": pocket_id,
                    "coordinates": pocket_coords,
                    "center": np.mean(pocket_coords, axis=0),
                    "volume": pocket_info.get(pocket_id, {}).get("volume", 0.0),
                    "druggability_score": pocket_info.get(pocket_id, {}).get("drug_score", 0.0),
                    "n_alpha_spheres": len(pocket_coords),
                }
                
                pockets.append(pocket_data)
                
            except Exception as e:
                self.logger.warning(f"Failed to parse pocket file {pocket_file}: {e}")
                continue
        
        return pockets

    def _parse_fpocket_info_file(self, info_file: Path) -> Dict[str, Dict[str, float]]:
        """Parse FPocket info file for pocket properties."""
        
        pocket_info = {}
        
        try:
            with open(info_file) as f:
                current_pocket = None
                
                for line in f:
                    line = line.strip()
                    
                    if line.startswith("Pocket"):
                        # Extract pocket ID
                        pocket_id = int(line.split()[1].rstrip(":"))
                        current_pocket = pocket_id
                        pocket_info[pocket_id] = {}
                    
                    elif current_pocket is not None and ":" in line:
                        key, value = line.split(":", 1)
                        key = key.strip().lower()
                        value = value.strip()
                        
                        try:
                            if key in ["volume", "drug_score", "mean_local_hydrophobic_density"]:
                                pocket_info[current_pocket][key] = float(value)
                        except ValueError:
                            continue
        
        except Exception as e:
            self.logger.warning(f"Failed to parse info file: {e}")
        
        return pocket_info

    def _extract_pocket_id_from_filename(self, filename: str) -> int:
        """Extract pocket ID from filename."""
        # Example: protein_pocket1.pqr -> 1
        import re
        match = re.search(r"pocket(\d+)", filename)
        return int(match.group(1)) if match else 0

    def _parse_pocket_coordinates(self, pocket_file: Path) -> np.ndarray:
        """Parse pocket coordinates from PQR file."""
        
        coords = []
        
        with open(pocket_file) as f:
            for line in f:
                if line.startswith("ATOM") or line.startswith("HETATM"):
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords.append([x, y, z])
        
        return np.array(coords) if coords else np.zeros((0, 3))

    def _cluster_pockets_across_conformers(self, pocket_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Cluster pockets across conformers based on spatial proximity."""
        
        if not pocket_data:
            return []
        
        # Group pockets by center proximity (threshold: 5 Å)
        threshold = 5.0
        clusters = []
        
        for pocket in pocket_data:
            center = pocket["center"]
            
            # Find matching cluster
            matched = False
            for cluster in clusters:
                cluster_center = np.mean([p["center"] for p in cluster["pockets"]], axis=0)
                distance = np.linalg.norm(center - cluster_center)
                
                if distance <= threshold:
                    cluster["pockets"].append(pocket)
                    matched = True
                    break
            
            # Create new cluster if no match
            if not matched:
                clusters.append({
                    "cluster_id": len(clusters),
                    "pockets": [pocket],
                })
        
        return clusters

    def _extract_pocket_features(self, pocket_clusters: List[Dict[str, Any]]) -> np.ndarray:
        """Extract feature matrix from pocket clusters."""
        
        if not pocket_clusters:
            # Return empty matrix with correct number of features
            return np.zeros((0, self.feature_dimension))
        
        features = []
        
        for cluster in pocket_clusters:
            pockets = cluster["pockets"]
            
            # Calculate cluster statistics
            volumes = [p["volume"] for p in pockets]
            drug_scores = [p["druggability_score"] for p in pockets]
            n_alpha_spheres = [p["n_alpha_spheres"] for p in pockets]
            
            # Center statistics
            centers = np.array([p["center"] for p in pockets])
            center_mean = np.mean(centers, axis=0)
            center_std = np.std(centers, axis=0) if len(centers) > 1 else np.zeros(3)
            
            # Feature vector (23 features total)
            feature_vector = np.array([
                # Volume statistics
                np.mean(volumes),
                np.std(volumes) if len(volumes) > 1 else 0.0,
                np.min(volumes),
                np.max(volumes),
                
                # Druggability statistics  
                np.mean(drug_scores),
                np.std(drug_scores) if len(drug_scores) > 1 else 0.0,
                np.min(drug_scores),
                np.max(drug_scores),
                
                # Alpha sphere statistics
                np.mean(n_alpha_spheres),
                np.std(n_alpha_spheres) if len(n_alpha_spheres) > 1 else 0.0,
                
                # Pocket center coordinates
                center_mean[0], center_mean[1], center_mean[2],
                
                # Pocket center variability
                center_std[0], center_std[1], center_std[2],
                
                # Pocket persistence (opening frequency)
                len(pockets),  # Number of conformers where pocket appears
                
                # Geometric features
                self._calculate_pocket_sphericity(centers),
                self._calculate_pocket_compactness(centers),
                
                # Spatial distribution
                np.mean(np.linalg.norm(centers - center_mean, axis=1)),  # Mean deviation from center
                np.max(np.linalg.norm(centers - center_mean, axis=1)),   # Max deviation from center
                
                # Additional geometric descriptors
                self._calculate_pocket_asphericity(centers),
                self._calculate_pocket_eccentricity(centers),
                
                # Pocket size distribution
                len(set(volumes)),  # Number of unique volumes (discretized)
            ])
            
            features.append(feature_vector)
        
        return np.array(features)

    def _calculate_pocket_sphericity(self, centers: np.ndarray) -> float:
        """Calculate pocket sphericity."""
        if len(centers) < 2:
            return 1.0
        
        # Calculate radius of gyration
        centroid = np.mean(centers, axis=0)
        rg = np.sqrt(np.mean(np.sum((centers - centroid)**2, axis=1)))
        
        # Sphericity based on radius of gyration
        return min(1.0, 1.0 / (1.0 + rg))

    def _calculate_pocket_compactness(self, centers: np.ndarray) -> float:
        """Calculate pocket compactness."""
        if len(centers) < 2:
            return 1.0
        
        # Convex hull volume vs sphere volume
        try:
            from scipy.spatial import ConvexHull
            
            if len(centers) >= 4:  # Need at least 4 points for 3D hull
                hull = ConvexHull(centers)
                hull_volume = hull.volume
                
                # Volume of circumscribing sphere
                centroid = np.mean(centers, axis=0)
                max_radius = np.max(np.linalg.norm(centers - centroid, axis=1))
                sphere_volume = (4/3) * np.pi * max_radius**3
                
                return hull_volume / sphere_volume if sphere_volume > 0 else 0.0
            else:
                return 0.5
        
        except Exception:
            return 0.5

    def _calculate_pocket_asphericity(self, centers: np.ndarray) -> float:
        """Calculate pocket asphericity."""
        if len(centers) < 2:
            return 0.0
        
        # Eigenvalues of covariance matrix
        cov_matrix = np.cov(centers.T)
        eigenvals = np.linalg.eigvals(cov_matrix)
        eigenvals = np.sort(eigenvals)[::-1]  # Sort descending
        
        if eigenvals[0] > 0:
            return 1.0 - eigenvals[2] / eigenvals[0]
        else:
            return 0.0

    def _calculate_pocket_eccentricity(self, centers: np.ndarray) -> float:
        """Calculate pocket eccentricity."""
        if len(centers) < 2:
            return 0.0
        
        cov_matrix = np.cov(centers.T)
        eigenvals = np.linalg.eigvals(cov_matrix)
        eigenvals = np.sort(eigenvals)[::-1]
        
        if eigenvals[1] > 0:
            return np.sqrt(1.0 - eigenvals[1] / eigenvals[0])
        else:
            return 0.0

    def _check_fpocket_available(self) -> bool:
        """Check if FPocket is available in PATH."""
        return shutil.which("fpocket") is not None

    @property
    def feature_dimension(self) -> int:
        """FPocket produces 23 features per pocket."""
        return 23

    @property
    def requires_pockets(self) -> bool:
        """FPocket generates its own pockets."""
        return False

    def get_feature_names(self) -> List[str]:
        """Get descriptive names for FPocket features."""
        return [
            "volume_mean", "volume_std", "volume_min", "volume_max",
            "drug_score_mean", "drug_score_std", "drug_score_min", "drug_score_max", 
            "n_alpha_spheres_mean", "n_alpha_spheres_std",
            "center_x", "center_y", "center_z",
            "center_std_x", "center_std_y", "center_std_z",
            "pocket_persistence",
            "sphericity", "compactness",
            "mean_center_deviation", "max_center_deviation",
            "asphericity", "eccentricity",
            "volume_diversity"
        ]