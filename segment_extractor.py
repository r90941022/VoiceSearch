"""
Segment Extractor Module for Voice Search System

This module provides functionality to extract specific time segments from audio files.
Supports extracting individual segments, batch processing, and merging overlapping segments.

Dependencies:
    - ffmpeg-python: Python bindings for FFmpeg
    - ffmpeg: Must be installed on the system
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
from dataclasses import dataclass
import ffmpeg


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TimeSegment:
    """
    Represents a time segment in an audio file.

    Attributes:
        start_time: Start time in seconds
        end_time: End time in seconds
        label: Optional label for the segment
    """
    start_time: float
    end_time: float
    label: Optional[str] = None

    def __post_init__(self):
        """Validate segment times."""
        if self.start_time < 0:
            raise ValueError("Start time cannot be negative")
        if self.end_time <= self.start_time:
            raise ValueError("End time must be greater than start time")

    @property
    def duration(self) -> float:
        """Get segment duration in seconds."""
        return self.end_time - self.start_time

    def overlaps_with(self, other: 'TimeSegment') -> bool:
        """
        Check if this segment overlaps with another segment.

        Args:
            other: Another TimeSegment

        Returns:
            bool: True if segments overlap
        """
        return not (self.end_time <= other.start_time or self.start_time >= other.end_time)

    def merge_with(self, other: 'TimeSegment') -> 'TimeSegment':
        """
        Merge this segment with another overlapping segment.

        Args:
            other: Another TimeSegment to merge with

        Returns:
            TimeSegment: New merged segment
        """
        if not self.overlaps_with(other):
            raise ValueError("Cannot merge non-overlapping segments")

        merged_label = None
        if self.label and other.label:
            merged_label = f"{self.label}+{other.label}"
        elif self.label:
            merged_label = self.label
        elif other.label:
            merged_label = other.label

        return TimeSegment(
            start_time=min(self.start_time, other.start_time),
            end_time=max(self.end_time, other.end_time),
            label=merged_label
        )


class SegmentExtractor:
    """
    Extract specific time segments from audio files.

    Attributes:
        sample_rate (int): Output audio sample rate in Hz
        channels (int): Number of audio channels (1=mono, 2=stereo)
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        audio_codec: str = 'pcm_s16le'
    ):
        """
        Initialize the SegmentExtractor.

        Args:
            sample_rate: Output audio sample rate in Hz (default: 16000)
            channels: Number of audio channels, 1=mono, 2=stereo (default: 1)
            audio_codec: Audio codec for WAV output (default: pcm_s16le)
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.audio_codec = audio_codec

        # Verify ffmpeg is available
        self._verify_ffmpeg()

    def _verify_ffmpeg(self) -> None:
        """Verify that ffmpeg is installed and accessible."""
        try:
            ffmpeg.probe('dummy', cmd='ffmpeg')
        except ffmpeg.Error:
            # Expected error for dummy file, but ffmpeg is accessible
            pass
        except FileNotFoundError:
            logger.error("ffmpeg not found. Please install ffmpeg on your system.")
            raise RuntimeError(
                "ffmpeg is not installed or not in PATH. "
                "Please install ffmpeg to use this module."
            )

    def extract_segment(
        self,
        audio_path: Union[str, Path],
        start_time: float,
        end_time: float,
        output_path: Union[str, Path],
        overwrite: bool = False
    ) -> str:
        """
        Extract a specific time segment from an audio file.

        Args:
            audio_path: Path to the input audio file
            start_time: Start time in seconds
            end_time: End time in seconds
            output_path: Path for the output segment file
            overwrite: Whether to overwrite existing output file (default: False)

        Returns:
            str: Path to the extracted segment file

        Raises:
            FileNotFoundError: If audio file doesn't exist
            ValueError: If time parameters are invalid
            RuntimeError: If extraction fails
        """
        audio_path = Path(audio_path)
        output_path = Path(output_path)

        # Validate input file
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Validate time parameters
        if start_time < 0:
            raise ValueError("Start time cannot be negative")
        if end_time <= start_time:
            raise ValueError("End time must be greater than start time")

        # Get audio duration to validate segment bounds
        try:
            probe = ffmpeg.probe(str(audio_path))
            duration = float(probe['format']['duration'])

            if start_time >= duration:
                raise ValueError(
                    f"Start time {start_time}s exceeds audio duration {duration}s"
                )
            if end_time > duration:
                logger.warning(
                    f"End time {end_time}s exceeds audio duration {duration}s. "
                    f"Clipping to {duration}s"
                )
                end_time = duration
        except (KeyError, ValueError) as e:
            logger.warning(f"Could not verify audio duration: {e}")

        # Check if output file already exists
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Output file already exists: {output_path}. "
                "Use overwrite=True to replace it."
            )

        # Create output directory if it doesn't exist
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            logger.info(
                f"Extracting segment [{start_time:.2f}s - {end_time:.2f}s] "
                f"from {audio_path.name}"
            )

            # Extract segment using ffmpeg
            duration = end_time - start_time
            stream = ffmpeg.input(str(audio_path), ss=start_time, t=duration)
            stream = ffmpeg.output(
                stream,
                str(output_path),
                acodec=self.audio_codec,
                ar=self.sample_rate,
                ac=self.channels,
                format='wav'
            )

            # Run ffmpeg command
            ffmpeg.run(stream, overwrite_output=overwrite, quiet=True)

            logger.info(f"Successfully extracted segment to: {output_path}")
            return str(output_path)

        except ffmpeg.Error as e:
            error_msg = f"Failed to extract segment from {audio_path}"
            if hasattr(e, 'stderr') and e.stderr:
                error_msg += f": {e.stderr.decode()}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

    def extract_multiple_segments(
        self,
        audio_path: Union[str, Path],
        segments: List[Union[TimeSegment, Tuple[float, float]]],
        output_dir: Union[str, Path],
        name_template: str = "segment_{index}_{start}_{end}.wav",
        overwrite: bool = False
    ) -> Dict[int, Dict[str, Union[str, bool, Optional[str]]]]:
        """
        Extract multiple time segments from a single audio file.

        Args:
            audio_path: Path to the input audio file
            segments: List of TimeSegment objects or (start, end) tuples
            output_dir: Directory for output segment files
            name_template: Template for output filenames. Available placeholders:
                          {index}, {start}, {end}, {label} (default: "segment_{index}_{start}_{end}.wav")
            overwrite: Whether to overwrite existing output files (default: False)

        Returns:
            dict: Results dictionary with segment index as key
        """
        audio_path = Path(audio_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Convert tuples to TimeSegment objects
        segment_objects = []
        for seg in segments:
            if isinstance(seg, tuple):
                segment_objects.append(TimeSegment(start_time=seg[0], end_time=seg[1]))
            else:
                segment_objects.append(seg)

        results = {}
        logger.info(f"Extracting {len(segment_objects)} segments from {audio_path.name}")

        for i, segment in enumerate(segment_objects):
            try:
                # Generate output filename
                filename = name_template.format(
                    index=i,
                    start=f"{segment.start_time:.2f}",
                    end=f"{segment.end_time:.2f}",
                    label=segment.label or "unlabeled"
                )
                output_path = output_dir / filename

                # Extract segment
                output_file = self.extract_segment(
                    audio_path=audio_path,
                    start_time=segment.start_time,
                    end_time=segment.end_time,
                    output_path=output_path,
                    overwrite=overwrite
                )

                results[i] = {
                    'success': True,
                    'output_path': output_file,
                    'segment': segment,
                    'error': None
                }

            except Exception as e:
                logger.error(f"Failed to extract segment {i}: {str(e)}")
                results[i] = {
                    'success': False,
                    'output_path': None,
                    'segment': segment,
                    'error': str(e)
                }

        # Log summary
        success_count = sum(1 for r in results.values() if r['success'])
        fail_count = len(results) - success_count
        logger.info(
            f"Segment extraction complete. "
            f"Success: {success_count}, Failed: {fail_count}"
        )

        return results

    def merge_overlapping_segments(
        self,
        segments: List[TimeSegment],
        min_gap: float = 0.0
    ) -> List[TimeSegment]:
        """
        Merge overlapping or adjacent segments.

        Args:
            segments: List of TimeSegment objects
            min_gap: Minimum gap in seconds between segments to keep them separate.
                    Segments with gaps smaller than this will be merged (default: 0.0)

        Returns:
            list: List of merged TimeSegment objects
        """
        if not segments:
            return []

        # Sort segments by start time
        sorted_segments = sorted(segments, key=lambda s: s.start_time)

        merged = [sorted_segments[0]]

        for current in sorted_segments[1:]:
            last_merged = merged[-1]

            # Check if segments overlap or are within min_gap
            gap = current.start_time - last_merged.end_time

            if gap <= min_gap:
                # Merge segments
                merged[-1] = last_merged.merge_with(current)
            else:
                # Keep as separate segment
                merged.append(current)

        logger.info(
            f"Merged {len(segments)} segments into {len(merged)} segments "
            f"(min_gap={min_gap}s)"
        )

        return merged

    def extract_and_merge_segments(
        self,
        audio_path: Union[str, Path],
        segments: List[Union[TimeSegment, Tuple[float, float]]],
        output_path: Union[str, Path],
        min_gap: float = 0.5,
        overwrite: bool = False
    ) -> Tuple[str, List[TimeSegment]]:
        """
        Extract and merge overlapping segments into a single audio file.

        This method will:
        1. Merge overlapping/adjacent segments
        2. Extract each merged segment
        3. Concatenate all segments into a single output file

        Args:
            audio_path: Path to the input audio file
            segments: List of TimeSegment objects or (start, end) tuples
            output_path: Path for the merged output file
            min_gap: Minimum gap in seconds to keep segments separate (default: 0.5)
            overwrite: Whether to overwrite existing output file (default: False)

        Returns:
            tuple: (output_path, list of merged segments)

        Raises:
            FileNotFoundError: If audio file doesn't exist
            RuntimeError: If extraction or merging fails
        """
        audio_path = Path(audio_path)
        output_path = Path(output_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Convert tuples to TimeSegment objects
        segment_objects = []
        for seg in segments:
            if isinstance(seg, tuple):
                segment_objects.append(TimeSegment(start_time=seg[0], end_time=seg[1]))
            else:
                segment_objects.append(seg)

        # Merge overlapping segments
        merged_segments = self.merge_overlapping_segments(segment_objects, min_gap)

        if len(merged_segments) == 1:
            # Single segment, extract directly
            logger.info("Single merged segment, extracting directly")
            output_file = self.extract_segment(
                audio_path=audio_path,
                start_time=merged_segments[0].start_time,
                end_time=merged_segments[0].end_time,
                output_path=output_path,
                overwrite=overwrite
            )
            return output_file, merged_segments

        # Multiple segments, need to extract and concatenate
        logger.info(f"Extracting and concatenating {len(merged_segments)} segments")

        # Create temporary directory for individual segments
        temp_dir = output_path.parent / f".temp_{output_path.stem}"
        temp_dir.mkdir(exist_ok=True)

        try:
            # Extract all segments
            temp_files = []
            for i, segment in enumerate(merged_segments):
                temp_file = temp_dir / f"segment_{i}.wav"
                self.extract_segment(
                    audio_path=audio_path,
                    start_time=segment.start_time,
                    end_time=segment.end_time,
                    output_path=temp_file,
                    overwrite=True
                )
                temp_files.append(str(temp_file))

            # Concatenate all segments
            self._concatenate_audio_files(temp_files, output_path, overwrite)

            logger.info(f"Successfully merged segments to: {output_path}")
            return str(output_path), merged_segments

        finally:
            # Clean up temporary files
            import shutil
            if temp_dir.exists():
                shutil.rmtree(temp_dir)

    def _concatenate_audio_files(
        self,
        input_files: List[str],
        output_path: Union[str, Path],
        overwrite: bool = False
    ) -> None:
        """
        Concatenate multiple audio files into a single file.

        Args:
            input_files: List of input audio file paths
            output_path: Path for the concatenated output file
            overwrite: Whether to overwrite existing output file

        Raises:
            RuntimeError: If concatenation fails
        """
        output_path = Path(output_path)

        # Create concat file list for ffmpeg
        concat_file = output_path.parent / f".concat_{output_path.stem}.txt"

        try:
            # Write concat file
            with open(concat_file, 'w') as f:
                for file_path in input_files:
                    f.write(f"file '{Path(file_path).absolute()}'\n")

            # Concatenate using ffmpeg
            stream = ffmpeg.input(str(concat_file), format='concat', safe=0)
            stream = ffmpeg.output(
                stream,
                str(output_path),
                acodec='copy'
            )

            ffmpeg.run(stream, overwrite_output=overwrite, quiet=True)

        except ffmpeg.Error as e:
            error_msg = "Failed to concatenate audio files"
            if hasattr(e, 'stderr') and e.stderr:
                error_msg += f": {e.stderr.decode()}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        finally:
            # Clean up concat file
            if concat_file.exists():
                concat_file.unlink()

    def get_audio_duration(self, audio_path: Union[str, Path]) -> float:
        """
        Get the duration of an audio file in seconds.

        Args:
            audio_path: Path to the audio file

        Returns:
            float: Duration in seconds

        Raises:
            FileNotFoundError: If file doesn't exist
            RuntimeError: If duration cannot be determined
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            probe = ffmpeg.probe(str(audio_path))
            duration = float(probe['format']['duration'])
            return duration

        except (ffmpeg.Error, KeyError, ValueError) as e:
            error_msg = f"Failed to get duration for {audio_path}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e


def main():
    """Example usage of SegmentExtractor."""
    extractor = SegmentExtractor(sample_rate=16000, channels=1)

    # Example 1: Extract a single segment
    try:
        output_path = extractor.extract_segment(
            audio_path="example_audio.wav",
            start_time=10.0,
            end_time=20.5,
            output_path="segment_10_20.wav",
            overwrite=True
        )
        print(f"Segment extracted to: {output_path}")
    except Exception as e:
        print(f"Error: {e}")

    # Example 2: Extract multiple segments
    segments = [
        TimeSegment(start_time=5.0, end_time=10.0, label="intro"),
        TimeSegment(start_time=15.0, end_time=25.0, label="main"),
        TimeSegment(start_time=30.0, end_time=35.0, label="outro")
    ]

    results = extractor.extract_multiple_segments(
        audio_path="example_audio.wav",
        segments=segments,
        output_dir="segments",
        name_template="segment_{label}_{start}_{end}.wav",
        overwrite=True
    )

    for idx, result in results.items():
        if result['success']:
            print(f"Segment {idx}: {result['output_path']}")
        else:
            print(f"Segment {idx} failed: {result['error']}")

    # Example 3: Extract and merge overlapping segments
    overlapping_segments = [
        TimeSegment(start_time=10.0, end_time=20.0),
        TimeSegment(start_time=18.0, end_time=30.0),  # Overlaps with previous
        TimeSegment(start_time=35.0, end_time=45.0)
    ]

    try:
        output_path, merged = extractor.extract_and_merge_segments(
            audio_path="example_audio.wav",
            segments=overlapping_segments,
            output_path="merged_segments.wav",
            min_gap=0.5,
            overwrite=True
        )
        print(f"Merged segments extracted to: {output_path}")
        print(f"Merged into {len(merged)} segments:")
        for seg in merged:
            print(f"  [{seg.start_time:.2f}s - {seg.end_time:.2f}s]")
    except Exception as e:
        print(f"Error: {e}")

    # Example 4: Merge overlapping segments without extraction
    segments_to_merge = [
        TimeSegment(start_time=0.0, end_time=5.0, label="seg1"),
        TimeSegment(start_time=4.5, end_time=10.0, label="seg2"),  # Overlaps
        TimeSegment(start_time=9.5, end_time=15.0, label="seg3"),  # Overlaps
        TimeSegment(start_time=20.0, end_time=25.0, label="seg4")  # Separate
    ]

    merged_segments = extractor.merge_overlapping_segments(
        segments=segments_to_merge,
        min_gap=1.0  # Merge if gap is less than 1 second
    )

    print(f"\nOriginal segments: {len(segments_to_merge)}")
    print(f"Merged segments: {len(merged_segments)}")
    for i, seg in enumerate(merged_segments):
        print(f"  Segment {i}: [{seg.start_time:.2f}s - {seg.end_time:.2f}s] "
              f"duration={seg.duration:.2f}s label={seg.label}")


if __name__ == "__main__":
    main()
