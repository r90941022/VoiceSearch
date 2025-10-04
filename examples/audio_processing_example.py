"""
Audio Processing Example for Voice Search System

This example demonstrates how to use the audio_extractor and segment_extractor
modules together for a complete audio processing pipeline.

Usage:
    python audio_processing_example.py
"""

from pathlib import Path
from audio_extractor import AudioExtractor
from segment_extractor import SegmentExtractor, TimeSegment


def example_1_extract_audio_from_videos():
    """Example 1: Extract audio from video files."""
    print("\n=== Example 1: Extract Audio from Videos ===")

    extractor = AudioExtractor(sample_rate=16000, channels=1)

    # Single video extraction
    try:
        output_path = extractor.extract_audio(
            video_path="input_videos/interview.mp4",
            output_path="audio_output/interview.wav",
            overwrite=True
        )
        print(f"Audio extracted to: {output_path}")

        # Get audio info
        info = extractor.get_audio_info(output_path)
        print(f"Audio info: {info['sample_rate']}Hz, {info['channels']} channel(s), "
              f"{info['duration']:.2f}s duration")
    except Exception as e:
        print(f"Error: {e}")


def example_2_batch_extract_from_directory():
    """Example 2: Batch extract audio from all videos in a directory."""
    print("\n=== Example 2: Batch Extract from Directory ===")

    extractor = AudioExtractor(sample_rate=16000, channels=1)

    try:
        results = extractor.extract_from_directory(
            input_dir="input_videos",
            output_dir="audio_output",
            recursive=True,
            overwrite=True
        )

        print(f"\nProcessed {len(results)} files:")
        for video_path, result in results.items():
            status = "Success" if result['success'] else "Failed"
            print(f"  {status}: {Path(video_path).name}")

    except Exception as e:
        print(f"Error: {e}")


def example_3_extract_single_segment():
    """Example 3: Extract a specific time segment from audio."""
    print("\n=== Example 3: Extract Single Segment ===")

    extractor = SegmentExtractor(sample_rate=16000, channels=1)

    try:
        # Extract segment from 30s to 45s
        output_path = extractor.extract_segment(
            audio_path="audio_output/interview.wav",
            start_time=30.0,
            end_time=45.0,
            output_path="segments/interview_30_45.wav",
            overwrite=True
        )
        print(f"Segment extracted to: {output_path}")

    except Exception as e:
        print(f"Error: {e}")


def example_4_extract_multiple_segments():
    """Example 4: Extract multiple segments from audio."""
    print("\n=== Example 4: Extract Multiple Segments ===")

    extractor = SegmentExtractor(sample_rate=16000, channels=1)

    # Define segments with labels
    segments = [
        TimeSegment(start_time=10.0, end_time=25.0, label="question_1"),
        TimeSegment(start_time=35.0, end_time=55.0, label="answer_1"),
        TimeSegment(start_time=60.0, end_time=80.0, label="question_2"),
        TimeSegment(start_time=85.0, end_time=110.0, label="answer_2"),
    ]

    try:
        results = extractor.extract_multiple_segments(
            audio_path="audio_output/interview.wav",
            segments=segments,
            output_dir="segments",
            name_template="{label}_{start}_{end}.wav",
            overwrite=True
        )

        print(f"\nExtracted {len(results)} segments:")
        for idx, result in results.items():
            if result['success']:
                seg = result['segment']
                print(f"  Segment {idx} ({seg.label}): {seg.duration:.2f}s duration")

    except Exception as e:
        print(f"Error: {e}")


def example_5_merge_overlapping_segments():
    """Example 5: Extract and merge overlapping segments."""
    print("\n=== Example 5: Merge Overlapping Segments ===")

    extractor = SegmentExtractor(sample_rate=16000, channels=1)

    # Define overlapping segments (e.g., from voice detection results)
    segments = [
        TimeSegment(start_time=10.0, end_time=20.0, label="speech_1"),
        TimeSegment(start_time=18.5, end_time=30.0, label="speech_2"),  # Overlaps
        TimeSegment(start_time=29.0, end_time=45.0, label="speech_3"),  # Overlaps
        TimeSegment(start_time=60.0, end_time=75.0, label="speech_4"),  # Separate
    ]

    print(f"Original segments: {len(segments)}")
    for seg in segments:
        print(f"  [{seg.start_time:.1f}s - {seg.end_time:.1f}s] {seg.label}")

    # Merge overlapping segments
    merged = extractor.merge_overlapping_segments(segments, min_gap=1.0)

    print(f"\nMerged segments: {len(merged)}")
    for i, seg in enumerate(merged):
        print(f"  Segment {i+1}: [{seg.start_time:.1f}s - {seg.end_time:.1f}s] "
              f"duration={seg.duration:.2f}s")

    # Extract merged segments
    try:
        output_path, merged_segs = extractor.extract_and_merge_segments(
            audio_path="audio_output/interview.wav",
            segments=segments,
            output_path="segments/merged_speech.wav",
            min_gap=1.0,
            overwrite=True
        )
        print(f"\nMerged audio saved to: {output_path}")

    except Exception as e:
        print(f"Error: {e}")


def example_6_complete_pipeline():
    """Example 6: Complete pipeline - video to segmented audio."""
    print("\n=== Example 6: Complete Pipeline ===")

    # Step 1: Extract audio from video
    audio_extractor = AudioExtractor(sample_rate=16000, channels=1)

    try:
        print("Step 1: Extracting audio from video...")
        audio_path = audio_extractor.extract_audio(
            video_path="input_videos/podcast.mp4",
            output_path="audio_output/podcast.wav",
            overwrite=True
        )

        # Get audio duration
        segment_extractor = SegmentExtractor(sample_rate=16000, channels=1)
        duration = segment_extractor.get_audio_duration(audio_path)
        print(f"Audio extracted: {duration:.2f}s duration")

        # Step 2: Define segments of interest (e.g., from voice activity detection)
        print("\nStep 2: Extracting segments of interest...")
        segments = [
            TimeSegment(start_time=0.0, end_time=30.0, label="intro"),
            TimeSegment(start_time=45.0, end_time=180.0, label="main_discussion"),
            TimeSegment(start_time=200.0, end_time=240.0, label="conclusion"),
        ]

        # Step 3: Extract all segments
        results = segment_extractor.extract_multiple_segments(
            audio_path=audio_path,
            segments=segments,
            output_dir="segments/podcast",
            name_template="{label}.wav",
            overwrite=True
        )

        print(f"\nExtracted {len(results)} segments:")
        for idx, result in results.items():
            if result['success']:
                print(f"  {result['segment'].label}: {result['output_path']}")

        print("\nPipeline complete!")

    except Exception as e:
        print(f"Error: {e}")


def main():
    """Run all examples."""
    print("=" * 70)
    print("Audio Processing Examples for Voice Search System")
    print("=" * 70)

    print("\nNote: These examples require input video files to exist.")
    print("Create test files or modify paths as needed.")

    # Uncomment the examples you want to run:

    # example_1_extract_audio_from_videos()
    # example_2_batch_extract_from_directory()
    # example_3_extract_single_segment()
    # example_4_extract_multiple_segments()
    # example_5_merge_overlapping_segments()
    # example_6_complete_pipeline()

    print("\n" + "=" * 70)
    print("Examples complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
