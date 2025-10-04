"""
Voice Similarity Matching Engine

This module implements a sliding window approach to find voice matches
in audio files using cosine similarity on voice embeddings.
"""

import numpy as np
from typing import List, Tuple, Dict
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class MatchSegment:
    """Represents a matched audio segment with metadata."""
    start_time: float
    end_time: float
    similarity_score: float
    duration: float

    def __repr__(self):
        return (f"MatchSegment(start={self.start_time:.2f}s, "
                f"end={self.end_time:.2f}s, "
                f"score={self.similarity_score:.4f})")


class VoiceMatcher:
    """
    Voice similarity matching engine using sliding window approach.

    This class processes audio embeddings to find segments that match
    a reference voice pattern using cosine similarity.
    """

    def __init__(self,
                 similarity_threshold: float = 0.75,
                 window_size: float = 3.0,
                 hop_size: float = 0.5,
                 min_segment_duration: float = 1.0,
                 merge_threshold: float = 1.0):
        """
        Initialize the voice matcher.

        Args:
            similarity_threshold: Minimum cosine similarity score (0-1)
            window_size: Size of sliding window in seconds
            hop_size: Step size for sliding window in seconds
            min_segment_duration: Minimum duration for valid segments
            merge_threshold: Time gap threshold for merging nearby segments
        """
        self.similarity_threshold = similarity_threshold
        self.window_size = window_size
        self.hop_size = hop_size
        self.min_segment_duration = min_segment_duration
        self.merge_threshold = merge_threshold

        logger.info(f"VoiceMatcher initialized with threshold={similarity_threshold}, "
                   f"window_size={window_size}s, hop_size={hop_size}s")

    def cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score between 0 and 1
        """
        # Normalize vectors
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
        # Clamp to [0, 1] range (cosine similarity can be [-1, 1])
        return float(max(0.0, min(1.0, (similarity + 1) / 2)))

    def calculate_segment_similarity(self,
                                    reference_embedding: np.ndarray,
                                    target_embeddings: List[np.ndarray],
                                    start_idx: int,
                                    end_idx: int) -> float:
        """
        Calculate similarity between reference and a segment of target embeddings.

        Args:
            reference_embedding: Reference voice embedding
            target_embeddings: List of target embeddings
            start_idx: Start index in target embeddings
            end_idx: End index in target embeddings

        Returns:
            Average similarity score for the segment
        """
        if start_idx >= end_idx or end_idx > len(target_embeddings):
            return 0.0

        segment_embeddings = target_embeddings[start_idx:end_idx]
        similarities = [
            self.cosine_similarity(reference_embedding, emb)
            for emb in segment_embeddings
        ]

        # Use average similarity across the window
        return np.mean(similarities) if similarities else 0.0

    def sliding_window_match(self,
                            reference_embedding: np.ndarray,
                            target_embeddings: List[np.ndarray],
                            embeddings_per_second: float) -> List[MatchSegment]:
        """
        Apply sliding window to find matching segments.

        Args:
            reference_embedding: Reference voice embedding
            target_embeddings: List of target embeddings with timestamps
            embeddings_per_second: Rate of embeddings per second

        Returns:
            List of matched segments above threshold
        """
        if not target_embeddings:
            logger.warning("No target embeddings provided")
            return []

        matches = []
        window_frames = max(1, int(self.window_size * embeddings_per_second))
        hop_frames = max(1, int(self.hop_size * embeddings_per_second))

        logger.info(f"Scanning {len(target_embeddings)} embeddings with "
                   f"window_frames={window_frames}, hop_frames={hop_frames}")

        # Sliding window scan
        for start_idx in range(0, len(target_embeddings) - window_frames + 1, hop_frames):
            end_idx = start_idx + window_frames

            # Calculate similarity for this window
            similarity = self.calculate_segment_similarity(
                reference_embedding,
                target_embeddings,
                start_idx,
                end_idx
            )

            # Check if above threshold
            if similarity >= self.similarity_threshold:
                start_time = start_idx / embeddings_per_second
                end_time = end_idx / embeddings_per_second
                duration = end_time - start_time

                match = MatchSegment(
                    start_time=start_time,
                    end_time=end_time,
                    similarity_score=similarity,
                    duration=duration
                )
                matches.append(match)

        logger.info(f"Found {len(matches)} raw matches")
        return matches

    def merge_overlapping_segments(self, segments: List[MatchSegment]) -> List[MatchSegment]:
        """
        Merge overlapping or nearby segments to remove duplicates.

        Args:
            segments: List of matched segments

        Returns:
            Deduplicated list of merged segments
        """
        if not segments:
            return []

        # Sort by start time
        sorted_segments = sorted(segments, key=lambda x: x.start_time)
        merged = []
        current = sorted_segments[0]

        for next_seg in sorted_segments[1:]:
            # Check if segments overlap or are close enough to merge
            gap = next_seg.start_time - current.end_time

            if gap <= self.merge_threshold:
                # Merge segments - extend current segment
                current = MatchSegment(
                    start_time=current.start_time,
                    end_time=max(current.end_time, next_seg.end_time),
                    similarity_score=max(current.similarity_score, next_seg.similarity_score),
                    duration=max(current.end_time, next_seg.end_time) - current.start_time
                )
            else:
                # No overlap - save current and move to next
                if current.duration >= self.min_segment_duration:
                    merged.append(current)
                current = next_seg

        # Don't forget the last segment
        if current.duration >= self.min_segment_duration:
            merged.append(current)

        logger.info(f"Merged {len(segments)} segments into {len(merged)} segments")
        return merged

    def match(self,
             reference_embedding: np.ndarray,
             target_embeddings: List[np.ndarray],
             embeddings_per_second: float = 1.0) -> List[MatchSegment]:
        """
        Find all matching segments in target audio.

        Args:
            reference_embedding: Reference voice embedding
            target_embeddings: List of target embeddings
            embeddings_per_second: Rate of embeddings per second

        Returns:
            List of deduplicated matched segments with timestamps
        """
        logger.info("Starting voice matching process")

        # Validate inputs
        if reference_embedding is None or len(reference_embedding) == 0:
            raise ValueError("Reference embedding is empty")

        if not target_embeddings:
            logger.warning("No target embeddings to match against")
            return []

        # Apply sliding window matching
        raw_matches = self.sliding_window_match(
            reference_embedding,
            target_embeddings,
            embeddings_per_second
        )

        # Merge overlapping segments
        final_matches = self.merge_overlapping_segments(raw_matches)

        logger.info(f"Voice matching complete: {len(final_matches)} final matches")
        return final_matches

    def get_match_statistics(self, matches: List[MatchSegment]) -> Dict[str, float]:
        """
        Calculate statistics for matched segments.

        Args:
            matches: List of matched segments

        Returns:
            Dictionary with statistics
        """
        if not matches:
            return {
                "total_matches": 0,
                "total_duration": 0.0,
                "avg_similarity": 0.0,
                "max_similarity": 0.0,
                "min_similarity": 0.0
            }

        return {
            "total_matches": len(matches),
            "total_duration": sum(m.duration for m in matches),
            "avg_similarity": np.mean([m.similarity_score for m in matches]),
            "max_similarity": max(m.similarity_score for m in matches),
            "min_similarity": min(m.similarity_score for m in matches)
        }
