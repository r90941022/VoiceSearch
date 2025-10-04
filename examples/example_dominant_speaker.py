"""
Example usage of DominantSpeakerExtractor

This script demonstrates how to use the dominant speaker extraction functionality
to automatically identify and isolate the voice of the person who speaks the most.
"""

import os
from dominant_speaker_extractor import DominantSpeakerExtractor

def example_1_basic_extraction():
    """Example 1: Basic dominant speaker extraction."""
    print("\n" + "="*70)
    print("Example 1: Basic Dominant Speaker Extraction")
    print("="*70)

    # Initialize extractor
    extractor = DominantSpeakerExtractor()

    # Extract dominant speaker from audio file
    output_path, statistics = extractor.extract_dominant_speaker(
        audio_path="input_audio.wav",
        output_path="output/dominant_speaker.wav"
    )

    print(f"\n✓ Extracted dominant speaker to: {output_path}")
    print(f"\nSpeaker breakdown:")
    for speaker_id, stats in sorted(statistics.items(),
                                    key=lambda x: x[1].total_duration,
                                    reverse=True):
        print(f"  {speaker_id}: {stats.total_duration:.2f}s ({stats.percentage:.1f}%)")


def example_2_with_known_speaker_count():
    """Example 2: Extract when you know the number of speakers."""
    print("\n" + "="*70)
    print("Example 2: Extraction with Known Speaker Count")
    print("="*70)

    extractor = DominantSpeakerExtractor()

    # If you know there are exactly 2 speakers, specify it for better accuracy
    output_path, statistics = extractor.extract_dominant_speaker(
        audio_path="interview.wav",
        output_path="output/main_interviewee.wav",
        num_speakers=2  # More accurate when you know the count
    )

    print(f"\n✓ Extracted main interviewee to: {output_path}")


def example_3_extract_specific_speaker():
    """Example 3: Extract a specific speaker (not necessarily dominant)."""
    print("\n" + "="*70)
    print("Example 3: Extract Specific Speaker")
    print("="*70)

    extractor = DominantSpeakerExtractor()

    # First, perform diarization to see all speakers
    segments = extractor.perform_diarization("meeting.wav")
    statistics = extractor.get_speaker_statistics(segments)

    print("\nAvailable speakers:")
    for speaker_id, stats in statistics.items():
        print(f"  {speaker_id}: {stats.total_duration:.2f}s, {stats.num_segments} segments")

    # Extract a specific speaker (e.g., SPEAKER_01)
    output_path = extractor.extract_specific_speaker(
        audio_path="meeting.wav",
        speaker_id="SPEAKER_01",
        output_path="output/speaker_01.wav",
        segments=segments  # Reuse diarization results
    )

    print(f"\n✓ Extracted SPEAKER_01 to: {output_path}")


def example_4_batch_processing():
    """Example 4: Process multiple audio files."""
    print("\n" + "="*70)
    print("Example 4: Batch Processing Multiple Files")
    print("="*70)

    extractor = DominantSpeakerExtractor()

    audio_files = [
        "audio1.wav",
        "audio2.wav",
        "audio3.wav"
    ]

    for audio_file in audio_files:
        if not os.path.exists(audio_file):
            print(f"  Skipping {audio_file} (not found)")
            continue

        output_file = f"output/dominant_{os.path.basename(audio_file)}"

        try:
            output_path, statistics = extractor.extract_dominant_speaker(
                audio_path=audio_file,
                output_path=output_file,
                save_statistics=True
            )

            dominant = max(statistics.values(), key=lambda s: s.total_duration)
            print(f"  ✓ {audio_file} -> {output_path}")
            print(f"    Dominant: {dominant.speaker_id} ({dominant.percentage:.1f}%)")

        except Exception as e:
            print(f"  ✗ Failed to process {audio_file}: {e}")


def example_5_integration_with_voice_search():
    """Example 5: Integration with voice search pipeline."""
    print("\n" + "="*70)
    print("Example 5: Integration with Voice Search System")
    print("="*70)

    from voice_embedder import VoiceEmbedder

    # Step 1: Extract dominant speaker from reference audio
    print("\nStep 1: Extracting dominant speaker from reference audio...")
    extractor = DominantSpeakerExtractor()
    clean_reference, _ = extractor.extract_dominant_speaker(
        audio_path="reference_with_noise.wav",
        output_path="output/clean_reference.wav"
    )
    print(f"  ✓ Clean reference: {clean_reference}")

    # Step 2: Extract voice embedding from clean reference
    print("\nStep 2: Extracting voice embedding...")
    embedder = VoiceEmbedder()
    reference_embedding = embedder.extract_embedding(clean_reference)
    print(f"  ✓ Embedding extracted: shape {reference_embedding.shape}")

    # Step 3: Now use this embedding to search in other audio files
    print("\nStep 3: Searching for this voice in target audio...")
    target_embedding = embedder.extract_embedding("target_audio.wav")
    similarity = VoiceEmbedder.cosine_similarity(reference_embedding, target_embedding)

    print(f"  ✓ Similarity score: {similarity:.4f}")
    if similarity > 0.75:
        print("  → High confidence: Same speaker detected!")
    elif similarity > 0.65:
        print("  → Medium confidence: Likely the same speaker")
    else:
        print("  → Low confidence: Different speakers")


def example_6_advanced_configuration():
    """Example 6: Advanced configuration options."""
    print("\n" + "="*70)
    print("Example 6: Advanced Configuration")
    print("="*70)

    # Initialize with custom settings
    extractor = DominantSpeakerExtractor(
        device='cuda',  # Use GPU if available
        min_segment_duration=1.0,  # Ignore segments shorter than 1 second
        sample_rate=16000,  # Output sample rate
        auth_token="your_hf_token_here"  # Or use HF_TOKEN env variable
    )

    # Perform diarization only (without extraction)
    segments = extractor.perform_diarization("audio.wav", num_speakers=3)

    print(f"\nFound {len(segments)} segments:")
    for segment in segments[:5]:  # Show first 5
        print(f"  {segment}")

    # Get detailed statistics
    statistics = extractor.get_speaker_statistics(segments)

    print(f"\nDetailed statistics:")
    for speaker_id, stats in statistics.items():
        print(f"\n  {speaker_id}:")
        print(f"    Total duration: {stats.total_duration:.2f}s")
        print(f"    Number of segments: {stats.num_segments}")
        print(f"    Percentage: {stats.percentage:.1f}%")
        print(f"    Average segment length: {stats.total_duration/stats.num_segments:.2f}s")


def main():
    """Run all examples."""
    print("\n" + "="*70)
    print("DOMINANT SPEAKER EXTRACTOR - USAGE EXAMPLES")
    print("="*70)
    print("\nNote: These examples assume audio files exist.")
    print("      Modify the file paths according to your setup.")
    print("      Set HF_TOKEN environment variable before running.")
    print("\nExamples included:")
    print("  1. Basic dominant speaker extraction")
    print("  2. Extraction with known speaker count")
    print("  3. Extract specific speaker")
    print("  4. Batch processing multiple files")
    print("  5. Integration with voice search system")
    print("  6. Advanced configuration options")

    # Uncomment the examples you want to run:

    # example_1_basic_extraction()
    # example_2_with_known_speaker_count()
    # example_3_extract_specific_speaker()
    # example_4_batch_processing()
    # example_5_integration_with_voice_search()
    # example_6_advanced_configuration()

    print("\n" + "="*70)
    print("To run an example, uncomment it in the main() function.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
