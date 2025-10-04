#!/usr/bin/env python3
"""
Example usage of the Voice Search System

This script demonstrates how to use the VoiceSearchPipeline
programmatically (without command-line interface).
"""

from voice_matcher import VoiceMatcher, MatchSegment
import numpy as np
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_basic_matching():
    """Example: Basic voice matching with synthetic data."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Voice Matching")
    print("="*60)

    # Initialize matcher
    matcher = VoiceMatcher(
        similarity_threshold=0.75,
        window_size=3.0,
        hop_size=0.5
    )

    # Create synthetic embeddings (in real use, extract from audio)
    reference_embedding = np.random.randn(192)

    # Create target embeddings (10 seconds of audio at 1 embedding/second)
    target_embeddings = [np.random.randn(192) for _ in range(10)]

    # Add some similar segments to reference (simulate matches)
    target_embeddings[3] = reference_embedding + np.random.randn(192) * 0.1
    target_embeddings[4] = reference_embedding + np.random.randn(192) * 0.1
    target_embeddings[7] = reference_embedding + np.random.randn(192) * 0.1

    # Perform matching
    matches = matcher.match(
        reference_embedding,
        target_embeddings,
        embeddings_per_second=1.0
    )

    # Display results
    print(f"\nFound {len(matches)} matches:")
    for i, match in enumerate(matches, 1):
        print(f"  Match {i}: {match}")

    # Get statistics
    stats = matcher.get_match_statistics(matches)
    print(f"\nStatistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


def example_custom_parameters():
    """Example: Using custom matching parameters."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Custom Parameters")
    print("="*60)

    # Initialize with custom parameters
    matcher = VoiceMatcher(
        similarity_threshold=0.80,  # Higher threshold (more strict)
        window_size=2.0,            # Smaller window
        hop_size=0.25,              # Smaller hop (more overlap)
        min_segment_duration=1.5,   # Longer minimum duration
        merge_threshold=0.5         # Smaller merge threshold
    )

    print(f"Configuration:")
    print(f"  Threshold: {matcher.similarity_threshold}")
    print(f"  Window size: {matcher.window_size}s")
    print(f"  Hop size: {matcher.hop_size}s")
    print(f"  Min duration: {matcher.min_segment_duration}s")
    print(f"  Merge threshold: {matcher.merge_threshold}s")


def example_similarity_calculation():
    """Example: Direct similarity calculation."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Similarity Calculation")
    print("="*60)

    matcher = VoiceMatcher()

    # Create test embeddings
    embedding1 = np.random.randn(192)
    embedding2 = embedding1 + np.random.randn(192) * 0.1  # Similar
    embedding3 = np.random.randn(192)  # Different

    # Calculate similarities
    sim_similar = matcher.cosine_similarity(embedding1, embedding2)
    sim_different = matcher.cosine_similarity(embedding1, embedding3)

    print(f"Similarity (similar voices): {sim_similar:.4f}")
    print(f"Similarity (different voices): {sim_different:.4f}")


def example_full_pipeline():
    """Example: Complete pipeline usage (programmatic)."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Full Pipeline (Programmatic)")
    print("="*60)

    try:
        from main import VoiceSearchPipeline

        # Initialize pipeline
        pipeline = VoiceSearchPipeline(
            output_dir="output",
            similarity_threshold=0.75,
            window_size=3.0,
            hop_size=0.5
        )

        print("Pipeline initialized successfully!")
        print(f"Output directory: {pipeline.output_dir}")
        print(f"Segments directory: {pipeline.segments_dir}")
        print(f"Reports directory: {pipeline.reports_dir}")

        # To run the pipeline (uncomment with real files):
        # report = pipeline.run(
        #     reference_file="path/to/reference.wav",
        #     target="path/to/target.mp4"
        # )
        # print(f"Report generated: {report}")

    except ImportError as e:
        print(f"Could not import main.py: {e}")


def main():
    """Run all examples."""
    print("\n" + "="*70)
    print("VOICE SEARCH SYSTEM - USAGE EXAMPLES")
    print("="*70)

    example_basic_matching()
    example_custom_parameters()
    example_similarity_calculation()
    example_full_pipeline()

    print("\n" + "="*70)
    print("EXAMPLES COMPLETED")
    print("="*70)
    print("\nFor real usage with audio files, use:")
    print("  python main.py --reference voice.wav --target video.mp4")
    print("\nSee README.md for more information.")


if __name__ == "__main__":
    main()
