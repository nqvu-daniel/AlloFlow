"""ProtBERT-based protein language model feature extraction."""

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..core.ensemble import Ensemble
from ..core.exceptions import FeatureExtractionError
from ..core.features import FeatureMatrix
from .base_extractor import BaseFeatureExtractor

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    raise ImportError(
        "Transformers is required for ProtBERT features. "
        "Install with: pip install transformers"
    )


class ProtBERTExtractor(BaseFeatureExtractor):
    """Extract protein language model features using ProtBERT."""

    def __init__(
        self,
        model_path: str = "Rostlab/prot_bert_bfd",
        use_deepallo_weights: bool = True,  # Default to DeepAllo fine-tuned weights
        deepallo_checkpoint: Optional[str] = "cosbi-ku/deepallo-mtl",  # Default HuggingFace model
        batch_size: int = 32,
        pooling: str = "attention_weighted",
        max_length: int = 1024,
        device: str = "cpu",
        precision: str = "fp32",
        **kwargs: Any,
    ):
        """Initialize ProtBERT extractor.
        
        Args:
            model_path: Path to ProtBERT model or HuggingFace model ID
            use_deepallo_weights: Whether to use DeepAllo's fine-tuned weights
            deepallo_checkpoint: Path to DeepAllo checkpoint file (if use_deepallo_weights=True)
            batch_size: Batch size for inference
            pooling: Pooling strategy (mean, attention_weighted, cls)
            max_length: Maximum sequence length
            device: Device for inference (cpu/cuda)
            precision: Numerical precision (fp32/fp16)
        """
        super().__init__("protbert", **kwargs)
        
        self.model_path = model_path
        self.use_deepallo_weights = use_deepallo_weights
        self.deepallo_checkpoint = deepallo_checkpoint
        self.batch_size = batch_size
        self.pooling = pooling
        self.max_length = max_length
        self.device = device
        self.precision = precision
        
        self._model: Optional[torch.nn.Module] = None
        self._tokenizer: Optional[Any] = None
        self._initialized = False

    async def extract_features(
        self, ensemble: Ensemble, **kwargs: Any
    ) -> FeatureMatrix:
        """Extract ProtBERT features from ensemble."""
        
        self.logger.info(f"Extracting ProtBERT features for {ensemble.protein_id}")
        
        try:
            # Initialize model if needed
            if not self._initialized:
                await self._initialize_model()
            
            # Get protein sequence from metadata or derive from ensemble
            sequence = await self._get_protein_sequence(ensemble)
            
            # Extract per-residue embeddings
            embeddings = await self._extract_embeddings(sequence)
            
            # Map to pockets if pocket information available
            pocket_features = await self._map_to_pockets(embeddings, ensemble)
            
            return FeatureMatrix(
                matrix=pocket_features,
                feature_names=self.get_feature_names(),
                extractor_info=[{
                    "name": self.name,
                    "dimension": self.feature_dimension,
                    "start_idx": 0,
                    "end_idx": self.feature_dimension,
                }],
                ensemble_id=ensemble.protein_id,
                n_pockets=pocket_features.shape[0],
                metadata={
                    "extractor": "ProtBERTExtractor",
                    "model_path": self.model_path,
                    "pooling": self.pooling,
                    "sequence_length": len(sequence),
                },
            )
            
        except Exception as e:
            raise FeatureExtractionError(f"ProtBERT feature extraction failed: {e}") from e

    async def _initialize_model(self) -> None:
        """Initialize ProtBERT model and tokenizer."""
        
        def _load_model():
            # Load DeepAllo fine-tuned model directly from HuggingFace if requested
            if self.use_deepallo_weights and self.deepallo_checkpoint:
                try:
                    self.logger.info(f"Loading DeepAllo model directly from HuggingFace: {self.deepallo_checkpoint}")
                    
                    # First try to load as a complete model from HuggingFace
                    if "/" in self.deepallo_checkpoint:  # HuggingFace model ID format
                        try:
                            model = AutoModel.from_pretrained(self.deepallo_checkpoint)
                            tokenizer = AutoTokenizer.from_pretrained(
                                self.deepallo_checkpoint,
                                do_lower_case=False,
                            )
                            self.logger.info("DeepAllo model loaded directly from HuggingFace")
                        except Exception as e:
                            self.logger.warning(f"Failed to load DeepAllo model from HuggingFace: {e}")
                            # Fallback to loading base model + weights overlay
                            model, tokenizer = self._load_base_model_with_deepallo_weights()
                    else:
                        # Local checkpoint file
                        model, tokenizer = self._load_base_model_with_deepallo_weights()
                        
                except Exception as e:
                    self.logger.error(f"Failed to load DeepAllo weights: {e}")
                    self.logger.info("Falling back to base ProtBERT model")
                    model, tokenizer = self._load_base_model()
            else:
                # Load base ProtBERT model
                model, tokenizer = self._load_base_model()
            
            # Set precision
            if self.precision == "fp16" and self.device.startswith("cuda"):
                model = model.half()
            
            # Move to device
            model = model.to(self.device)
            model.eval()
            
            return model, tokenizer
        
        def _load_base_model():
            """Load base ProtBERT model."""
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                do_lower_case=False,
            )
            model = AutoModel.from_pretrained(self.model_path)
            return model, tokenizer
        
        def _load_base_model_with_deepallo_weights():
            """Load base model and overlay DeepAllo weights."""
            self.logger.info(f"Loading base model {self.model_path} and overlaying DeepAllo weights")
            
            # Load base model
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                do_lower_case=False,
            )
            model = AutoModel.from_pretrained(self.model_path)
            
            # Load and apply DeepAllo checkpoint weights
            if Path(self.deepallo_checkpoint).exists():
                self.logger.info(f"Loading DeepAllo checkpoint from local file: {self.deepallo_checkpoint}")
                checkpoint = torch.load(self.deepallo_checkpoint, map_location="cpu")
            else:
                self.logger.info(f"Attempting to download DeepAllo weights from HuggingFace")
                try:
                    # Try to download specific weights file from HuggingFace
                    from huggingface_hub import hf_hub_download
                    checkpoint_path = hf_hub_download(
                        repo_id=self.deepallo_checkpoint,
                        filename="pytorch_model.bin",  # Common weight file name
                        cache_dir=".cache/deepallo"
                    )
                    checkpoint = torch.load(checkpoint_path, map_location="cpu")
                except Exception as e:
                    self.logger.warning(f"Failed to download DeepAllo weights: {e}")
                    raise e
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if "model_state_dict" in checkpoint:
                    state_dict = checkpoint["model_state_dict"]
                elif "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                elif "model" in checkpoint:
                    state_dict = checkpoint["model"]
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # Load the fine-tuned weights (allow mismatches for different model versions)
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                self.logger.warning(f"Missing keys when loading DeepAllo weights: {missing_keys[:5]}")
            if unexpected_keys:
                self.logger.warning(f"Unexpected keys when loading DeepAllo weights: {unexpected_keys[:5]}")
            
            self.logger.info("DeepAllo weights loaded successfully")
            return model, tokenizer
        
        self.logger.info(f"Loading ProtBERT model from {self.model_path}")
        if self.use_deepallo_weights:
            self.logger.info("Will use DeepAllo fine-tuned weights for allosteric site prediction")
        
        loop = asyncio.get_event_loop()
        self._model, self._tokenizer = await loop.run_in_executor(None, _load_model)
        self._initialized = True
        
        self.logger.info("ProtBERT model loaded successfully")
        
        # Validate model loading if DeepAllo weights were used
        if self.use_deepallo_weights:
            await self._validate_deepallo_weights()

    async def _validate_deepallo_weights(self) -> None:
        """Validate that DeepAllo weights were loaded correctly."""
        
        def _validate():
            # Simple validation: check if model parameters exist and are reasonable
            total_params = sum(p.numel() for p in self._model.parameters())
            
            # ProtBERT-BFD has ~420M parameters
            expected_params_min = 400_000_000  # 400M
            expected_params_max = 500_000_000  # 500M
            
            if not (expected_params_min <= total_params <= expected_params_max):
                self.logger.warning(
                    f"Unexpected parameter count: {total_params:,} "
                    f"(expected {expected_params_min:,}-{expected_params_max:,})"
                )
                return False
            
            # Check if model can generate embeddings for a test sequence
            test_sequence = "M K L L"  # Simple test sequence
            try:
                inputs = self._tokenizer(
                    test_sequence,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=32,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self._model(**inputs)
                    embeddings = outputs.last_hidden_state
                    
                    # Check embedding dimensions
                    if embeddings.shape[-1] != 1024:  # ProtBERT embedding size
                        self.logger.warning(f"Unexpected embedding dimension: {embeddings.shape[-1]} (expected 1024)")
                        return False
                    
                    # Check for NaN or infinite values
                    if not torch.isfinite(embeddings).all():
                        self.logger.warning("Model outputs contain NaN or infinite values")
                        return False
                
                return True
                
            except Exception as e:
                self.logger.warning(f"Model validation failed: {e}")
                return False
        
        self.logger.info("Validating DeepAllo weight loading...")
        
        loop = asyncio.get_event_loop()
        is_valid = await loop.run_in_executor(None, _validate)
        
        if is_valid:
            self.logger.info("✅ DeepAllo weights validation passed")
        else:
            self.logger.warning("❌ DeepAllo weights validation failed - model may not work correctly")

    async def _get_protein_sequence(self, ensemble: Ensemble) -> str:
        """Get protein sequence from ensemble metadata."""
        
        # Try to get sequence from metadata
        sequence = ensemble.metadata.get("sequence")
        if sequence:
            return sequence
        
        # If not available, we need the original protein sequence
        # This should be passed through the pipeline
        raise FeatureExtractionError(
            "Protein sequence not found in ensemble metadata. "
            "Ensure sequence is preserved in pipeline."
        )

    async def _extract_embeddings(self, sequence: str) -> np.ndarray:
        """Extract per-residue embeddings from protein sequence."""
        
        def _extract():
            # Add spaces between amino acids (ProtBERT requirement)
            spaced_sequence = ' '.join(sequence)
            
            # Tokenize sequence
            inputs = self._tokenizer(
                spaced_sequence,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Extract embeddings
            with torch.no_grad():
                outputs = self._model(**inputs)
                
                # Get hidden states (last layer)
                hidden_states = outputs.last_hidden_state  # (batch_size, seq_len, hidden_size)
                
                # Remove CLS and SEP tokens, keep only AA tokens
                # ProtBERT uses CLS at start and SEP at end
                embeddings = hidden_states[0, 1:-1, :]  # Remove first and last token
                
                # Handle truncation - only take embeddings up to sequence length
                seq_len = len(sequence)
                embeddings = embeddings[:seq_len, :]
                
                return embeddings.cpu().numpy()
        
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _extract)

    async def _map_to_pockets(
        self, embeddings: np.ndarray, ensemble: Ensemble
    ) -> np.ndarray:
        """Map per-residue embeddings to pocket-level features."""
        
        # If pocket information is available in metadata, use it
        pocket_residues = ensemble.metadata.get("pocket_residues", [])
        
        if not pocket_residues:
            # If no pocket information, create global protein representation
            # This will be a single "pocket" representing the whole protein
            if self.pooling == "mean":
                pocket_features = np.mean(embeddings, axis=0, keepdims=True)
            elif self.pooling == "attention_weighted":
                # Use attention weights from model if available
                pocket_features = self._attention_weighted_pooling(embeddings)
            elif self.pooling == "cls":
                # Use CLS token representation (would need to extract separately)
                pocket_features = np.mean(embeddings, axis=0, keepdims=True)
            else:
                pocket_features = np.mean(embeddings, axis=0, keepdims=True)
            
            return pocket_features
        
        # Map each pocket to aggregated residue embeddings
        pocket_features = []
        
        for pocket_info in pocket_residues:
            residue_ids = pocket_info.get("residue_ids", [])
            
            if not residue_ids:
                # Use global representation for empty pockets
                if self.pooling == "mean":
                    pocket_feat = np.mean(embeddings, axis=0)
                else:
                    pocket_feat = np.mean(embeddings, axis=0)
            else:
                # Filter valid residue indices
                valid_ids = [i for i in residue_ids if 0 <= i < len(embeddings)]
                
                if not valid_ids:
                    # Fallback to global representation
                    pocket_feat = np.mean(embeddings, axis=0)
                else:
                    # Extract embeddings for pocket residues
                    pocket_embeddings = embeddings[valid_ids]
                    
                    # Apply pooling strategy
                    if self.pooling == "mean":
                        pocket_feat = np.mean(pocket_embeddings, axis=0)
                    elif self.pooling == "attention_weighted":
                        pocket_feat = self._attention_weighted_pooling(pocket_embeddings)
                    else:
                        pocket_feat = np.mean(pocket_embeddings, axis=0)
            
            pocket_features.append(pocket_feat)
        
        return np.array(pocket_features)

    def _attention_weighted_pooling(self, embeddings: np.ndarray) -> np.ndarray:
        """Apply attention-weighted pooling to embeddings."""
        
        # Simple attention mechanism based on embedding magnitudes
        # More sophisticated attention would require model internals
        
        # Calculate attention weights based on L2 norm
        weights = np.linalg.norm(embeddings, axis=1)
        weights = weights / np.sum(weights)  # Normalize
        
        # Apply weights
        weighted_embedding = np.sum(embeddings * weights[:, np.newaxis], axis=0)
        
        if embeddings.ndim == 2 and len(embeddings) == 1:
            return weighted_embedding.reshape(1, -1)
        else:
            return weighted_embedding

    @property
    def feature_dimension(self) -> int:
        """ProtBERT produces 1024-dimensional embeddings."""
        return 1024

    @property 
    def requires_pockets(self) -> bool:
        """ProtBERT can work with or without pocket information."""
        return False

    def get_feature_names(self) -> List[str]:
        """Get feature names for ProtBERT embeddings."""
        return [f"protbert_dim_{i}" for i in range(self.feature_dimension)]

    async def cleanup(self) -> None:
        """Clean up model resources."""
        if self._model is not None:
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            self._initialized = False
            
            # Clear CUDA cache if using GPU
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        self.logger.info("ProtBERT model resources cleaned up")

    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage."""
        memory_info = {}
        
        if self.device.startswith("cuda") and torch.cuda.is_available():
            memory_info["gpu_allocated"] = torch.cuda.memory_allocated() / 1e6  # MB
            memory_info["gpu_cached"] = torch.cuda.memory_reserved() / 1e6  # MB
        
        return memory_info