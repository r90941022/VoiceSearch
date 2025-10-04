"""
Voice Embedding Extraction Module for Voice Search System

This module provides functionality to extract speaker embeddings from audio files
using deep learning models. The embeddings can be used for speaker identification
and similarity comparison across different audio files.

Model: pyannote/embedding (wespeaker-voxceleb-resnet34-LM)
This model is specifically trained for speaker recognition tasks and produces
robust embeddings suitable for cosine similarity comparison.
"""

import logging
import warnings
from pathlib import Path
from typing import Union, List, Optional, Tuple
import numpy as np

# Suppress warnings
warnings.filterwarnings('ignore')

try:
    import torch
    import torchaudio
    from pyannote.audio import Inference
    from pyannote.audio.pipelines.utils import get_model
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False
    logging.warning("pyannote.audio not available. Please install: pip install pyannote.audio")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VoiceEmbedder:
    """
    Voice embedding extractor using deep learning models.

    This class provides methods to extract speaker embeddings from audio files
    using pre-trained models from pyannote.audio. The embeddings are normalized
    and suitable for cosine similarity comparison.

    Attributes:
        model_name (str): Name of the pre-trained model to use
        device (str): Device to run inference on ('cuda' or 'cpu')
        sample_rate (int): Target sample rate for audio processing
        inference (Inference): Pyannote inference model
    """

    def __init__(
        self,
        model_name: str = "pyannote/embedding",
        device: Optional[str] = None,
        sample_rate: int = 16000
    ):
        """
        Initialize the voice embedder.

        Args:
            model_name (str): Pre-trained model identifier
            device (str, optional): Device for inference ('cuda' or 'cpu').
                                   Auto-detects if None.
            sample_rate (int): Target sample rate for audio processing (default: 16kHz)

        Raises:
            ImportError: If required dependencies are not installed
            RuntimeError: If model loading fails
        """
        if not PYANNOTE_AVAILABLE:
            raise ImportError(
                "pyannote.audio is not available. Install with: "
                "pip install pyannote.audio torch torchaudio"
            )

        self.model_name = model_name
        self.sample_rate = sample_rate

        # Determine device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        logger.info(f"Initializing VoiceEmbedder with model: {model_name}")
        logger.info(f"Using device: {self.device}")

        try:
            # Initialize the inference model
            self.inference = Inference(
                model_name,
                device=torch.device(self.device)
            )
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise RuntimeError(f"Model initialization failed: {str(e)}")

    def _load_and_preprocess_audio(
        self,
        audio_path: Union[str, Path]
    ) -> Tuple[torch.Tensor, int]:
        """
        Load and preprocess audio file.

        Args:
            audio_path: Path to the audio file

        Returns:
            Tuple of (waveform tensor, original sample rate)

        Raises:
            FileNotFoundError: If audio file doesn't exist
            RuntimeError: If audio loading fails
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            # Load audio file
            waveform, original_sr = torchaudio.load(str(audio_path))
            logger.debug(f"Loaded audio: {audio_path} (SR: {original_sr}Hz)")

            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
                logger.debug("Converted stereo to mono")

            # Resample if necessary
            if original_sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=original_sr,
                    new_freq=self.sample_rate
                )
                waveform = resampler(waveform)
                logger.debug(f"Resampled from {original_sr}Hz to {self.sample_rate}Hz")

            return waveform, original_sr

        except Exception as e:
            logger.error(f"Failed to load audio file {audio_path}: {str(e)}")
            raise RuntimeError(f"Audio loading failed: {str(e)}")

    def _normalize_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Normalize audio waveform.

        Args:
            waveform: Input audio tensor

        Returns:
            Normalized audio tensor
        """
        # Normalize to [-1, 1] range
        max_val = torch.abs(waveform).max()
        if max_val > 0:
            waveform = waveform / max_val

        return waveform

    def extract_embedding(
        self,
        audio_path: Union[str, Path],
        normalize: bool = True
    ) -> np.ndarray:
        """
        Extract voice embedding from a single audio file.

        Args:
            audio_path: Path to the audio file
            normalize: Whether to normalize the audio before processing

        Returns:
            numpy array containing the embedding vector

        Raises:
            FileNotFoundError: If audio file doesn't exist
            RuntimeError: If embedding extraction fails
        """
        try:
            logger.info(f"Extracting embedding from: {audio_path}")

            # Load and preprocess audio
            waveform, _ = self._load_and_preprocess_audio(audio_path)

            # Normalize if requested
            if normalize:
                waveform = self._normalize_audio(waveform)

            # Prepare input format for pyannote
            # pyannote expects dictionary with 'waveform' and 'sample_rate'
            audio_input = {
                'waveform': waveform,
                'sample_rate': self.sample_rate
            }

            # Extract embedding
            embedding = self.inference(audio_input)

            # Convert to numpy array
            if isinstance(embedding, torch.Tensor):
                embedding = embedding.cpu().numpy()

            # Ensure it's 1D
            if len(embedding.shape) > 1:
                embedding = embedding.squeeze()

            logger.info(f"Embedding extracted successfully (shape: {embedding.shape})")

            return embedding

        except FileNotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to extract embedding: {str(e)}")
            raise RuntimeError(f"Embedding extraction failed: {str(e)}")

    def extract_embeddings_batch(
        self,
        audio_paths: List[Union[str, Path]],
        normalize: bool = True,
        skip_errors: bool = False
    ) -> List[Optional[np.ndarray]]:
        """
        Extract voice embeddings from multiple audio files.

        Args:
            audio_paths: List of paths to audio files
            normalize: Whether to normalize audio before processing
            skip_errors: If True, skip files that fail and return None for them.
                        If False, raise exception on first error.

        Returns:
            List of embedding arrays (or None for failed files if skip_errors=True)

        Raises:
            RuntimeError: If extraction fails and skip_errors=False
        """
        logger.info(f"Starting batch processing of {len(audio_paths)} files")

        embeddings = []
        success_count = 0
        fail_count = 0

        for i, audio_path in enumerate(audio_paths):
            try:
                logger.info(f"Processing file {i+1}/{len(audio_paths)}: {audio_path}")
                embedding = self.extract_embedding(audio_path, normalize=normalize)
                embeddings.append(embedding)
                success_count += 1

            except Exception as e:
                logger.error(f"Failed to process {audio_path}: {str(e)}")
                fail_count += 1

                if skip_errors:
                    embeddings.append(None)
                else:
                    raise RuntimeError(
                        f"Batch processing failed at file {i+1}/{len(audio_paths)}: {str(e)}"
                    )

        logger.info(
            f"Batch processing complete: {success_count} successful, "
            f"{fail_count} failed"
        )

        return embeddings

    def extract_embedding_from_array(
        self,
        audio_array: np.ndarray,
        sample_rate: int,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Extract embedding from an audio array.

        Args:
            audio_array: Audio data as numpy array
            sample_rate: Sample rate of the audio data
            normalize: Whether to normalize the audio before processing

        Returns:
            numpy array containing the embedding vector

        Raises:
            RuntimeError: If embedding extraction fails
        """
        try:
            logger.debug("Extracting embedding from audio array")

            # Convert to torch tensor
            waveform = torch.from_numpy(audio_array).float()

            # Ensure 2D shape (channels, samples)
            if len(waveform.shape) == 1:
                waveform = waveform.unsqueeze(0)

            # Convert to mono if needed
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)

            # Resample if necessary
            if sample_rate != self.sample_rate:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate,
                    new_freq=self.sample_rate
                )
                waveform = resampler(waveform)

            # Normalize if requested
            if normalize:
                waveform = self._normalize_audio(waveform)

            # Prepare input
            audio_input = {
                'waveform': waveform,
                'sample_rate': self.sample_rate
            }

            # Extract embedding
            embedding = self.inference(audio_input)

            # Convert to numpy
            if isinstance(embedding, torch.Tensor):
                embedding = embedding.cpu().numpy()

            if len(embedding.shape) > 1:
                embedding = embedding.squeeze()

            logger.debug(f"Embedding extracted from array (shape: {embedding.shape})")

            return embedding

        except Exception as e:
            logger.error(f"Failed to extract embedding from array: {str(e)}")
            raise RuntimeError(f"Embedding extraction from array failed: {str(e)}")

    @staticmethod
    def cosine_similarity(
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score between -1 and 1
            (1 = identical, 0 = orthogonal, -1 = opposite)

        Raises:
            ValueError: If embeddings have different dimensions
        """
        if embedding1.shape != embedding2.shape:
            raise ValueError(
                f"Embedding dimensions don't match: "
                f"{embedding1.shape} vs {embedding2.shape}"
            )

        # Normalize embeddings
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            logger.warning("One or both embeddings have zero norm")
            return 0.0

        # Calculate cosine similarity
        similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)

        return float(similarity)

    @staticmethod
    def compare_embeddings_batch(
        query_embedding: np.ndarray,
        candidate_embeddings: List[np.ndarray]
    ) -> List[float]:
        """
        Compare a query embedding against multiple candidate embeddings.

        Args:
            query_embedding: The query embedding vector
            candidate_embeddings: List of candidate embedding vectors

        Returns:
            List of cosine similarity scores
        """
        similarities = []

        for candidate in candidate_embeddings:
            if candidate is None:
                similarities.append(0.0)
            else:
                try:
                    similarity = VoiceEmbedder.cosine_similarity(
                        query_embedding,
                        candidate
                    )
                    similarities.append(similarity)
                except Exception as e:
                    logger.error(f"Failed to compare embeddings: {str(e)}")
                    similarities.append(0.0)

        return similarities

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.

        Returns:
            Integer dimension of the embedding vectors
        """
        # Create a dummy audio tensor to get embedding dimension
        dummy_audio = {
            'waveform': torch.randn(1, self.sample_rate),  # 1 second of audio
            'sample_rate': self.sample_rate
        }

        with torch.no_grad():
            dummy_embedding = self.inference(dummy_audio)

        if isinstance(dummy_embedding, torch.Tensor):
            return dummy_embedding.shape[-1]
        else:
            return len(dummy_embedding)

    def __repr__(self) -> str:
        """String representation of the embedder."""
        return (
            f"VoiceEmbedder(model={self.model_name}, "
            f"device={self.device}, "
            f"sample_rate={self.sample_rate})"
        )


# Convenience function for quick embedding extraction
def extract_voice_embedding(
    audio_path: Union[str, Path],
    model_name: str = "pyannote/embedding",
    device: Optional[str] = None
) -> np.ndarray:
    """
    Convenience function to extract a single voice embedding.

    Args:
        audio_path: Path to the audio file
        model_name: Pre-trained model to use
        device: Device for inference ('cuda' or 'cpu')

    Returns:
        numpy array containing the embedding vector
    """
    embedder = VoiceEmbedder(model_name=model_name, device=device)
    return embedder.extract_embedding(audio_path)


if __name__ == "__main__":
    """
    Example usage and testing.
    """
    import sys

    # Set up logging for demo
    logging.basicConfig(level=logging.INFO)

    print("=" * 70)
    print("Voice Embedder Module - Demo")
    print("=" * 70)

    # Check if pyannote is available
    if not PYANNOTE_AVAILABLE:
        print("\nERROR: pyannote.audio is not installed!")
        print("Install with: pip install pyannote.audio torch torchaudio")
        sys.exit(1)

    # Initialize embedder
    print("\n1. Initializing Voice Embedder...")
    try:
        embedder = VoiceEmbedder()
        print(f"   {embedder}")
        print(f"   Embedding dimension: {embedder.get_embedding_dimension()}")
    except Exception as e:
        print(f"   Failed to initialize: {str(e)}")
        sys.exit(1)

    # Demo with example files (if provided as command line arguments)
    if len(sys.argv) > 1:
        print("\n2. Processing audio files...")
        audio_files = sys.argv[1:]

        try:
            # Extract embeddings
            embeddings = embedder.extract_embeddings_batch(
                audio_files,
                skip_errors=True
            )

            print(f"\n3. Results:")
            for i, (file, emb) in enumerate(zip(audio_files, embeddings)):
                if emb is not None:
                    print(f"   File {i+1}: {Path(file).name}")
                    print(f"   Embedding shape: {emb.shape}")
                    print(f"   Embedding norm: {np.linalg.norm(emb):.4f}")
                else:
                    print(f"   File {i+1}: {Path(file).name} - FAILED")

            # Compare embeddings if we have multiple
            if len([e for e in embeddings if e is not None]) >= 2:
                print(f"\n4. Similarity Matrix:")
                valid_embeddings = [e for e in embeddings if e is not None]
                valid_files = [f for f, e in zip(audio_files, embeddings) if e is not None]

                print("   " + " " * 20, end="")
                for i, f in enumerate(valid_files):
                    print(f"File{i+1:2d}", end="  ")
                print()

                for i, (emb1, file1) in enumerate(zip(valid_embeddings, valid_files)):
                    print(f"   File{i+1:2d} ({Path(file1).name[:15]:15s})", end="  ")
                    for emb2 in valid_embeddings:
                        sim = VoiceEmbedder.cosine_similarity(emb1, emb2)
                        print(f"{sim:6.3f}", end="  ")
                    print()

        except Exception as e:
            print(f"   Error during processing: {str(e)}")
            sys.exit(1)
    else:
        print("\n2. No audio files provided for testing")
        print("   Usage: python voice_embedder.py <audio_file1> [audio_file2] ...")

    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)
