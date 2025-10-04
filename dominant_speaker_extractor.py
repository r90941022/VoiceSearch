"""
Dominant Speaker Extractor Module

This module automatically identifies and extracts the voice of the person who speaks
the most in an audio file. It uses speaker diarization to separate different speakers
and isolates the dominant speaker's voice segments.

Key Features:
- Automatic speaker diarization (who speaks when)
- Identify the speaker with the longest speaking time
- Extract and merge all segments from the dominant speaker
- Provide speaker statistics (speaking time, number of segments)
- Clean single-speaker output suitable for voice matching

Dependencies:
    - pyannote.audio (speaker diarization)
    - torch, torchaudio (deep learning backend)
    - pydub (audio manipulation)
    - numpy (numerical operations)

Author: Voice Search System
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import json

import numpy as np
import torch
from pyannote.audio import Pipeline
from pydub import AudioSegment

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    """Represents a time segment where a specific speaker is talking.

    Attributes:
        speaker_id: Identifier for the speaker (e.g., "SPEAKER_00", "SPEAKER_01")
        start_time: Start time in seconds
        end_time: End time in seconds
        duration: Duration in seconds (calculated automatically)
    """
    speaker_id: str
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        """Calculate segment duration."""
        return self.end_time - self.start_time

    def __repr__(self) -> str:
        return f"SpeakerSegment({self.speaker_id}, {self.start_time:.2f}s-{self.end_time:.2f}s, {self.duration:.2f}s)"


@dataclass
class SpeakerStatistics:
    """Statistics for a speaker in the audio file.

    Attributes:
        speaker_id: Identifier for the speaker
        total_duration: Total speaking time in seconds
        num_segments: Number of speaking segments
        segments: List of all segments for this speaker
        percentage: Percentage of total speaking time
    """
    speaker_id: str
    total_duration: float
    num_segments: int
    segments: List[SpeakerSegment]
    percentage: float

    def __repr__(self) -> str:
        return (f"SpeakerStatistics({self.speaker_id}: "
                f"{self.total_duration:.2f}s, {self.num_segments} segments, "
                f"{self.percentage:.1f}%)")


class DominantSpeakerExtractor:
    """Extract the dominant speaker's voice from an audio file.

    This class uses speaker diarization to identify all speakers in an audio file,
    determines which speaker talks the most, and extracts their voice segments
    into a clean single-speaker audio file.

    Attributes:
        device: Device to run the model on ('cuda' or 'cpu')
        pipeline: Pyannote speaker diarization pipeline
        min_segment_duration: Minimum segment duration to consider (seconds)
        sample_rate: Sample rate for audio processing
    """

    def __init__(
        self,
        device: Optional[str] = None,
        min_segment_duration: float = 0.5,
        sample_rate: int = 16000,
        auth_token: Optional[str] = None
    ):
        """Initialize the dominant speaker extractor.

        Args:
            device: Device to use ('cuda' or 'cpu'). Auto-detects if None.
            min_segment_duration: Minimum segment duration in seconds to consider.
            sample_rate: Target sample rate for audio processing.
            auth_token: HuggingFace authentication token (required for pyannote models).
                       Can also be set via HF_TOKEN environment variable.

        Raises:
            RuntimeError: If authentication token is not provided
            RuntimeError: If model loading fails
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.min_segment_duration = min_segment_duration
        self.sample_rate = sample_rate

        logger.info(f"Initializing DominantSpeakerExtractor on {self.device}")

        # Get authentication token
        self.auth_token = auth_token or os.environ.get('HF_TOKEN')
        if not self.auth_token:
            raise RuntimeError(
                "HuggingFace authentication token required. "
                "Either pass auth_token parameter or set HF_TOKEN environment variable. "
                "Get your token at: https://huggingface.co/settings/tokens"
            )

        # Load speaker diarization pipeline
        try:
            logger.info("Loading speaker diarization pipeline (this may take a moment)...")
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=self.auth_token
            )
            self.pipeline.to(torch.device(self.device))
            logger.info("Speaker diarization pipeline loaded successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to load speaker diarization pipeline: {e}")

    def perform_diarization(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None
    ) -> List[SpeakerSegment]:
        """Perform speaker diarization on an audio file.

        Args:
            audio_path: Path to the audio file
            num_speakers: Expected number of speakers (None for auto-detection)

        Returns:
            List of SpeakerSegment objects with speaker labels and timestamps

        Raises:
            FileNotFoundError: If audio file doesn't exist
            RuntimeError: If diarization fails
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info(f"Performing speaker diarization on: {audio_path}")

        try:
            # Run diarization
            diarization_params = {}
            if num_speakers is not None:
                diarization_params['num_speakers'] = num_speakers

            diarization = self.pipeline(audio_path, **diarization_params)

            # Convert to SpeakerSegment objects
            segments = []
            # pyannote 4.0 returns DiarizeOutput with .speaker_diarization attribute
            annotation = diarization.speaker_diarization if hasattr(diarization, 'speaker_diarization') else diarization

            for turn, _, speaker in annotation.itertracks(yield_label=True):
                seg = SpeakerSegment(
                    speaker_id=str(speaker),
                    start_time=turn.start,
                    end_time=turn.end
                )

                # Filter out very short segments
                if seg.duration >= self.min_segment_duration:
                    segments.append(seg)

            logger.info(f"Diarization complete: found {len(set(s.speaker_id for s in segments))} speakers, "
                       f"{len(segments)} segments")

            return segments

        except Exception as e:
            raise RuntimeError(f"Diarization failed: {e}")

    def get_speaker_statistics(
        self,
        segments: List[SpeakerSegment]
    ) -> Dict[str, SpeakerStatistics]:
        """Calculate statistics for all speakers.

        Args:
            segments: List of speaker segments from diarization

        Returns:
            Dictionary mapping speaker_id to SpeakerStatistics
        """
        # Group segments by speaker
        speaker_segments: Dict[str, List[SpeakerSegment]] = {}
        for segment in segments:
            if segment.speaker_id not in speaker_segments:
                speaker_segments[segment.speaker_id] = []
            speaker_segments[segment.speaker_id].append(segment)

        # Calculate total duration
        total_speaking_time = sum(s.duration for s in segments)

        # Build statistics for each speaker
        statistics = {}
        for speaker_id, speaker_segs in speaker_segments.items():
            total_duration = sum(s.duration for s in speaker_segs)
            percentage = (total_duration / total_speaking_time * 100) if total_speaking_time > 0 else 0

            statistics[speaker_id] = SpeakerStatistics(
                speaker_id=speaker_id,
                total_duration=total_duration,
                num_segments=len(speaker_segs),
                segments=speaker_segs,
                percentage=percentage
            )

        return statistics

    def identify_dominant_speaker(
        self,
        statistics: Dict[str, SpeakerStatistics]
    ) -> str:
        """Identify the speaker with the longest speaking time.

        Args:
            statistics: Speaker statistics dictionary

        Returns:
            Speaker ID of the dominant speaker

        Raises:
            ValueError: If no speakers found
        """
        if not statistics:
            raise ValueError("No speakers found in statistics")

        dominant_speaker = max(statistics.values(), key=lambda s: s.total_duration)

        logger.info(f"Dominant speaker: {dominant_speaker.speaker_id} "
                   f"({dominant_speaker.total_duration:.2f}s, {dominant_speaker.percentage:.1f}%)")

        return dominant_speaker.speaker_id

    def extract_speaker_audio(
        self,
        audio_path: str,
        segments: List[SpeakerSegment],
        output_path: str,
        crossfade_ms: int = 10
    ) -> str:
        """Extract and merge audio segments for a specific speaker.

        Args:
            audio_path: Path to the original audio file
            segments: List of segments to extract
            output_path: Path to save the extracted audio
            crossfade_ms: Crossfade duration in milliseconds when merging segments

        Returns:
            Path to the extracted audio file

        Raises:
            FileNotFoundError: If audio file doesn't exist
            ValueError: If no segments provided
            RuntimeError: If extraction fails
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if not segments:
            raise ValueError("No segments provided for extraction")

        logger.info(f"Extracting {len(segments)} segments from {audio_path}")

        try:
            # Load the audio file
            audio = AudioSegment.from_file(audio_path)

            # Sort segments by start time
            sorted_segments = sorted(segments, key=lambda s: s.start_time)

            # Extract and merge segments
            merged_audio = None
            for i, segment in enumerate(sorted_segments):
                # Convert times to milliseconds
                start_ms = int(segment.start_time * 1000)
                end_ms = int(segment.end_time * 1000)

                # Extract segment
                segment_audio = audio[start_ms:end_ms]

                # Merge with previous segments
                if merged_audio is None:
                    merged_audio = segment_audio
                else:
                    # Use crossfade for smooth transition
                    merged_audio = merged_audio.append(segment_audio, crossfade=crossfade_ms)

            # Create output directory if needed
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

            # Export merged audio
            # Determine format from output_path extension
            output_format = Path(output_path).suffix[1:] if Path(output_path).suffix else "mp3"
            merged_audio.export(
                output_path,
                format=output_format,
                parameters=["-ar", str(self.sample_rate), "-ac", "1"]
            )

            logger.info(f"Extracted audio saved to: {output_path} "
                       f"(duration: {len(merged_audio)/1000:.2f}s)")

            return output_path

        except Exception as e:
            raise RuntimeError(f"Failed to extract speaker audio: {e}")

    def extract_dominant_speaker(
        self,
        audio_path: str,
        output_path: str,
        num_speakers: Optional[int] = None,
        save_statistics: bool = True
    ) -> Tuple[str, Dict[str, SpeakerStatistics]]:
        """Automatically extract the dominant speaker from an audio file.

        This is the main method that orchestrates the entire process:
        1. Perform speaker diarization
        2. Calculate speaker statistics
        3. Identify dominant speaker
        4. Extract and merge dominant speaker's segments

        Args:
            audio_path: Path to the input audio file
            output_path: Path to save the extracted dominant speaker audio
            num_speakers: Expected number of speakers (None for auto-detection)
            save_statistics: Whether to save speaker statistics to JSON file

        Returns:
            Tuple of (output_path, statistics_dict)

        Raises:
            FileNotFoundError: If input audio file doesn't exist
            RuntimeError: If any step in the process fails
        """
        logger.info(f"Starting dominant speaker extraction from: {audio_path}")

        # Step 1: Perform diarization
        segments = self.perform_diarization(audio_path, num_speakers)

        # Step 2: Calculate statistics
        statistics = self.get_speaker_statistics(segments)

        # Log statistics
        logger.info("Speaker statistics:")
        for stats in sorted(statistics.values(), key=lambda s: s.total_duration, reverse=True):
            logger.info(f"  {stats}")

        # Step 3: Identify dominant speaker
        dominant_speaker_id = self.identify_dominant_speaker(statistics)

        # Step 4: Extract dominant speaker's audio
        dominant_segments = statistics[dominant_speaker_id].segments
        output_path = self.extract_speaker_audio(
            audio_path,
            dominant_segments,
            output_path
        )

        # Save statistics if requested
        if save_statistics:
            stats_path = output_path.rsplit('.', 1)[0] + '_statistics.json'
            self._save_statistics(statistics, stats_path, dominant_speaker_id)

        logger.info(f"Dominant speaker extraction complete!")
        logger.info(f"  Output: {output_path}")
        logger.info(f"  Dominant speaker: {dominant_speaker_id}")
        logger.info(f"  Duration: {statistics[dominant_speaker_id].total_duration:.2f}s "
                   f"({statistics[dominant_speaker_id].percentage:.1f}% of total)")

        return output_path, statistics

    def extract_specific_speaker(
        self,
        audio_path: str,
        speaker_id: str,
        output_path: str,
        segments: Optional[List[SpeakerSegment]] = None,
        num_speakers: Optional[int] = None
    ) -> str:
        """Extract a specific speaker's audio.

        Args:
            audio_path: Path to the input audio file
            speaker_id: ID of the speaker to extract
            output_path: Path to save the extracted audio
            segments: Pre-computed segments (if None, will perform diarization)
            num_speakers: Expected number of speakers for diarization

        Returns:
            Path to the extracted audio file

        Raises:
            ValueError: If specified speaker not found
        """
        # Perform diarization if segments not provided
        if segments is None:
            segments = self.perform_diarization(audio_path, num_speakers)

        # Filter segments for specific speaker
        speaker_segments = [s for s in segments if s.speaker_id == speaker_id]

        if not speaker_segments:
            available_speakers = sorted(set(s.speaker_id for s in segments))
            raise ValueError(
                f"Speaker '{speaker_id}' not found. "
                f"Available speakers: {', '.join(available_speakers)}"
            )

        # Extract audio
        return self.extract_speaker_audio(audio_path, speaker_segments, output_path)

    def _save_statistics(
        self,
        statistics: Dict[str, SpeakerStatistics],
        output_path: str,
        dominant_speaker_id: str
    ) -> None:
        """Save speaker statistics to JSON file.

        Args:
            statistics: Speaker statistics dictionary
            output_path: Path to save JSON file
            dominant_speaker_id: ID of the dominant speaker
        """
        stats_data = {
            "dominant_speaker": dominant_speaker_id,
            "total_speakers": len(statistics),
            "speakers": {}
        }

        for speaker_id, stats in statistics.items():
            stats_data["speakers"][speaker_id] = {
                "total_duration": round(stats.total_duration, 2),
                "num_segments": stats.num_segments,
                "percentage": round(stats.percentage, 2),
                "is_dominant": speaker_id == dominant_speaker_id,
                "segments": [
                    {
                        "start": round(s.start_time, 2),
                        "end": round(s.end_time, 2),
                        "duration": round(s.duration, 2)
                    }
                    for s in stats.segments
                ]
            }

        with open(output_path, 'w') as f:
            json.dump(stats_data, f, indent=2)

        logger.info(f"Statistics saved to: {output_path}")


def main():
    """Example usage of DominantSpeakerExtractor."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python dominant_speaker_extractor.py <audio_file> [output_file] [--num-speakers N]")
        print("\nExample:")
        print("  python dominant_speaker_extractor.py interview.wav")
        print("  python dominant_speaker_extractor.py interview.wav dominant_speaker.wav")
        print("  python dominant_speaker_extractor.py interview.wav output.wav --num-speakers 2")
        print("\nNote: Requires HF_TOKEN environment variable for pyannote.audio")
        print("      Get your token at: https://huggingface.co/settings/tokens")
        return

    audio_path = sys.argv[1]

    # Parse arguments
    output_path = "dominant_speaker.wav"
    num_speakers = None

    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == "--num-speakers" and i + 1 < len(sys.argv):
            num_speakers = int(sys.argv[i + 1])
            i += 2
        else:
            output_path = sys.argv[i]
            i += 1

    try:
        # Initialize extractor
        extractor = DominantSpeakerExtractor()

        # Extract dominant speaker
        output_file, statistics = extractor.extract_dominant_speaker(
            audio_path,
            output_path,
            num_speakers=num_speakers
        )

        print(f"\n✓ Success!")
        print(f"  Dominant speaker audio: {output_file}")
        print(f"  Statistics: {output_file.rsplit('.', 1)[0]}_statistics.json")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        logger.exception("Extraction failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
