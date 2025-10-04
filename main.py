#!/usr/bin/env python3
"""
Voice Search System - Main Program

Orchestrates the complete voice search pipeline:
1. (Optional) Dominant speaker extraction from reference audio
2. Audio extraction from video files
3. Voice embedding extraction
4. Voice similarity matching
5. Segment extraction and export
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import numpy as np

# Import custom modules (assumes they exist in the same directory)
try:
    from voice_matcher import VoiceMatcher, MatchSegment
    from dominant_speaker_extractor import DominantSpeakerExtractor
except ImportError as e:
    print(f"Error: Required module not found. {e}")
    print("Please ensure all required modules are in the same directory.")
    sys.exit(1)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('voice_search.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class VoiceSearchPipeline:
    """
    Complete voice search pipeline orchestrator.

    Coordinates all stages from audio extraction to match reporting.
    """

    def __init__(self,
                 output_dir: str = "output",
                 similarity_threshold: float = 0.75,
                 window_size: float = 3.0,
                 hop_size: float = 0.5,
                 auto_extract_speaker: bool = False,
                 hf_token: str = None):
        """
        Initialize the voice search pipeline.

        Args:
            output_dir: Directory for output files
            similarity_threshold: Minimum similarity score for matches
            window_size: Size of sliding window in seconds
            hop_size: Step size for sliding window in seconds
            auto_extract_speaker: Automatically extract dominant speaker from reference
            hf_token: HuggingFace token for speaker extraction (or use HF_TOKEN env var)
        """
        self.output_dir = Path(output_dir)
        self.segments_dir = self.output_dir / "matched_segments"
        self.reports_dir = self.output_dir / "reports"
        self.clean_reference_dir = self.output_dir / "clean_reference"

        # Create output directories
        self.segments_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.clean_reference_dir.mkdir(parents=True, exist_ok=True)

        # Initialize matcher
        self.matcher = VoiceMatcher(
            similarity_threshold=similarity_threshold,
            window_size=window_size,
            hop_size=hop_size
        )

        # Initialize dominant speaker extractor if needed
        self.auto_extract_speaker = auto_extract_speaker
        self.speaker_extractor = None
        if auto_extract_speaker:
            try:
                self.speaker_extractor = DominantSpeakerExtractor(auth_token=hf_token)
                logger.info("Dominant speaker extraction enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize speaker extractor: {e}")
                logger.warning("Continuing without auto speaker extraction")
                self.auto_extract_speaker = False

        logger.info(f"VoiceSearchPipeline initialized with output_dir={output_dir}")

    def extract_audio_from_video(self, video_path: str, output_audio_path: str) -> bool:
        """
        Extract audio from video file using ffmpeg.

        Args:
            video_path: Path to input video file
            output_audio_path: Path to output audio file

        Returns:
            True if successful, False otherwise
        """
        import subprocess

        try:
            logger.info(f"Extracting audio from {video_path}")

            # Use ffmpeg to extract audio
            cmd = [
                'ffmpeg',
                '-i', video_path,
                '-vn',  # No video
                '-acodec', 'pcm_s16le',  # PCM 16-bit
                '-ar', '16000',  # 16kHz sample rate
                '-ac', '1',  # Mono
                '-y',  # Overwrite output
                output_audio_path
            ]

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )

            logger.info(f"Audio extracted successfully to {output_audio_path}")
            return True

        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to extract audio: {e.stderr.decode()}")
            return False
        except FileNotFoundError:
            logger.error("ffmpeg not found. Please install ffmpeg.")
            return False

    def load_audio(self, audio_path: str) -> tuple:
        """
        Load audio file and return waveform and sample rate.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (waveform, sample_rate)
        """
        try:
            import librosa
            logger.info(f"Loading audio from {audio_path}")
            waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
            logger.info(f"Audio loaded: duration={len(waveform)/sr:.2f}s, sr={sr}Hz")
            return waveform, sr
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            raise

    def extract_embeddings(self, audio_path: str) -> tuple:
        """
        Extract voice embeddings from audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (embeddings_list, embeddings_per_second)
        """
        try:
            # Placeholder for actual embedding extraction
            # In real implementation, use a voice encoder model like:
            # - SpeechBrain's ECAPA-TDNN
            # - Resemblyzer
            # - PyAnnote.audio
            logger.info(f"Extracting embeddings from {audio_path}")

            waveform, sr = self.load_audio(audio_path)

            # Simulate embedding extraction (replace with actual model)
            # For demonstration, create dummy embeddings
            duration = len(waveform) / sr
            embeddings_per_second = 1.0  # 1 embedding per second
            num_embeddings = int(duration * embeddings_per_second)

            # In real implementation, use actual voice encoder
            # embeddings = voice_encoder.encode_audio(waveform)
            embeddings = [np.random.randn(192) for _ in range(num_embeddings)]

            logger.info(f"Extracted {len(embeddings)} embeddings "
                       f"({embeddings_per_second} per second)")

            return embeddings, embeddings_per_second

        except Exception as e:
            logger.error(f"Failed to extract embeddings: {e}")
            raise

    def extract_reference_embedding(self, reference_path: str) -> tuple:
        """
        Extract single embedding from reference voice sample.
        Optionally extracts dominant speaker first if enabled.

        Args:
            reference_path: Path to reference audio file

        Returns:
            Tuple of (reference_embedding, processed_reference_path)
        """
        processed_reference = reference_path

        # Extract dominant speaker if enabled
        if self.auto_extract_speaker and self.speaker_extractor:
            logger.info("Auto-extracting dominant speaker from reference...")
            try:
                clean_ref_filename = f"clean_{Path(reference_path).stem}.wav"
                clean_ref_path = str(self.clean_reference_dir / clean_ref_filename)

                processed_reference, statistics = self.speaker_extractor.extract_dominant_speaker(
                    audio_path=reference_path,
                    output_path=clean_ref_path,
                    save_statistics=True
                )

                # Log speaker statistics
                dominant_stats = max(statistics.values(), key=lambda s: s.total_duration)
                logger.info(f"Dominant speaker extracted: {dominant_stats.speaker_id} "
                          f"({dominant_stats.total_duration:.2f}s, {dominant_stats.percentage:.1f}%)")

            except Exception as e:
                logger.warning(f"Failed to extract dominant speaker: {e}")
                logger.warning("Using original reference file instead")
                processed_reference = reference_path

        logger.info(f"Extracting reference embedding from {processed_reference}")

        embeddings, _ = self.extract_embeddings(processed_reference)

        if not embeddings:
            raise ValueError("Failed to extract reference embedding")

        # Use average of all embeddings as reference
        reference_embedding = np.mean(embeddings, axis=0)
        logger.info("Reference embedding extracted successfully")

        return reference_embedding, processed_reference

    def extract_segment(self,
                       source_audio: str,
                       start_time: float,
                       end_time: float,
                       output_path: str) -> bool:
        """
        Extract audio segment from source file.

        Args:
            source_audio: Path to source audio file
            start_time: Start time in seconds
            end_time: End time in seconds
            output_path: Path to output segment file

        Returns:
            True if successful, False otherwise
        """
        import subprocess

        try:
            duration = end_time - start_time

            cmd = [
                'ffmpeg',
                '-i', source_audio,
                '-ss', str(start_time),
                '-t', str(duration),
                '-acodec', 'copy',
                '-y',
                output_path
            ]

            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            logger.info(f"Extracted segment {start_time:.2f}s-{end_time:.2f}s to {output_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to extract segment: {e}")
            return False

    def process_single_file(self,
                           reference_embedding: np.ndarray,
                           target_file: str) -> Dict[str, Any]:
        """
        Process a single target file for voice matches.

        Args:
            reference_embedding: Reference voice embedding
            target_file: Path to target audio/video file

        Returns:
            Dictionary with results
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {target_file}")
        logger.info(f"{'='*60}")

        target_path = Path(target_file)
        audio_path = target_file

        # If video file, extract audio first
        if target_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']:
            audio_path = str(self.output_dir / f"temp_{target_path.stem}.wav")
            if not self.extract_audio_from_video(target_file, audio_path):
                return {
                    "file": target_file,
                    "status": "error",
                    "error": "Failed to extract audio from video"
                }

        # Extract embeddings from target
        try:
            target_embeddings, embeddings_per_second = self.extract_embeddings(audio_path)
        except Exception as e:
            return {
                "file": target_file,
                "status": "error",
                "error": str(e)
            }

        # Perform matching
        matches = self.matcher.match(
            reference_embedding,
            target_embeddings,
            embeddings_per_second
        )

        # Extract matched segments
        extracted_segments = []
        for i, match in enumerate(matches):
            segment_filename = (f"{target_path.stem}_"
                              f"segment_{i+1}_"
                              f"{match.start_time:.1f}s-{match.end_time:.1f}s.wav")
            segment_path = str(self.segments_dir / segment_filename)

            if self.extract_segment(audio_path, match.start_time, match.end_time, segment_path):
                extracted_segments.append(segment_filename)

        # Get statistics
        stats = self.matcher.get_match_statistics(matches)

        # Clean up temporary audio file if it was extracted
        if audio_path != target_file:
            try:
                os.remove(audio_path)
            except:
                pass

        return {
            "file": target_file,
            "status": "success",
            "matches": [
                {
                    "start_time": m.start_time,
                    "end_time": m.end_time,
                    "duration": m.duration,
                    "similarity_score": m.similarity_score
                }
                for m in matches
            ],
            "extracted_segments": extracted_segments,
            "statistics": stats
        }

    def process_directory(self,
                         reference_embedding: np.ndarray,
                         target_dir: str) -> List[Dict[str, Any]]:
        """
        Process all audio/video files in a directory.

        Args:
            reference_embedding: Reference voice embedding
            target_dir: Path to directory containing target files

        Returns:
            List of results for each file
        """
        target_path = Path(target_dir)
        audio_extensions = {'.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac'}
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
        valid_extensions = audio_extensions | video_extensions

        # Find all valid files
        files = [
            str(f) for f in target_path.rglob('*')
            if f.is_file() and f.suffix.lower() in valid_extensions
        ]

        logger.info(f"Found {len(files)} files to process")

        results = []
        for i, file_path in enumerate(files, 1):
            logger.info(f"\nProcessing file {i}/{len(files)}")
            result = self.process_single_file(reference_embedding, file_path)
            results.append(result)

        return results

    def generate_report(self, results: List[Dict[str, Any]], reference_file: str) -> str:
        """
        Generate JSON report of all results.

        Args:
            results: List of processing results
            reference_file: Path to reference voice file

        Returns:
            Path to generated report file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"voice_search_report_{timestamp}.json"
        report_path = self.reports_dir / report_filename

        report = {
            "timestamp": datetime.now().isoformat(),
            "reference_file": reference_file,
            "configuration": {
                "similarity_threshold": self.matcher.similarity_threshold,
                "window_size": self.matcher.window_size,
                "hop_size": self.matcher.hop_size
            },
            "results": results,
            "summary": {
                "total_files_processed": len(results),
                "files_with_matches": sum(1 for r in results if r.get("matches")),
                "total_matches": sum(len(r.get("matches", [])) for r in results),
                "total_match_duration": sum(
                    r.get("statistics", {}).get("total_duration", 0) for r in results
                )
            }
        }

        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        logger.info(f"\nReport saved to: {report_path}")
        return str(report_path)

    def run(self, reference_file: str, target: str) -> str:
        """
        Run the complete voice search pipeline.

        Args:
            reference_file: Path to reference voice sample
            target: Path to target file or directory

        Returns:
            Path to generated report
        """
        logger.info("\n" + "="*70)
        logger.info("VOICE SEARCH PIPELINE STARTED")
        logger.info("="*70)

        # Extract reference embedding
        logger.info("\n[1/4] Extracting reference voice embedding...")
        reference_embedding, processed_reference = self.extract_reference_embedding(reference_file)
        if processed_reference != reference_file:
            logger.info(f"Using cleaned reference: {processed_reference}")

        # Process target(s)
        target_path = Path(target)

        if target_path.is_file():
            logger.info("\n[2/4] Processing single target file...")
            results = [self.process_single_file(reference_embedding, target)]
        elif target_path.is_dir():
            logger.info("\n[2/4] Processing target directory...")
            results = self.process_directory(reference_embedding, target)
        else:
            raise ValueError(f"Target path does not exist: {target}")

        # Generate report
        logger.info("\n[3/4] Generating report...")
        report_path = self.generate_report(results, reference_file)

        # Print summary
        logger.info("\n" + "="*70)
        logger.info("VOICE SEARCH PIPELINE COMPLETED")
        logger.info("="*70)
        logger.info(f"Reference file: {reference_file}")
        logger.info(f"Target: {target}")
        logger.info(f"Files processed: {len(results)}")
        logger.info(f"Total matches: {sum(len(r.get('matches', [])) for r in results)}")
        logger.info(f"Report: {report_path}")
        logger.info(f"Segments: {self.segments_dir}")
        logger.info("="*70)

        return report_path


def main():
    """Main entry point for command-line interface."""
    parser = argparse.ArgumentParser(
        description="Voice Search System - Find voice matches in audio/video files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Search for voice in a single video file
  python main.py --reference speaker.wav --target video.mp4

  # Auto-extract dominant speaker from reference (recommended for noisy reference)
  python main.py --reference interview.wav --target video.mp4 --auto-extract-speaker

  # Search in all files in a directory
  python main.py --reference speaker.wav --target /path/to/videos/

  # Adjust similarity threshold
  python main.py --reference speaker.wav --target video.mp4 --threshold 0.8

  # Configure window parameters
  python main.py --reference speaker.wav --target video.mp4 --window 2.5 --hop 0.25
        """
    )

    parser.add_argument(
        '--reference', '-r',
        required=True,
        help='Path to reference voice sample (audio file)'
    )

    parser.add_argument(
        '--target', '-t',
        required=True,
        help='Path to target audio/video file or directory'
    )

    parser.add_argument(
        '--output', '-o',
        default='output',
        help='Output directory for results (default: output)'
    )

    parser.add_argument(
        '--threshold',
        type=float,
        default=0.75,
        help='Similarity threshold 0-1 (default: 0.75)'
    )

    parser.add_argument(
        '--window',
        type=float,
        default=3.0,
        help='Sliding window size in seconds (default: 3.0)'
    )

    parser.add_argument(
        '--hop',
        type=float,
        default=0.5,
        help='Sliding window hop size in seconds (default: 0.5)'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )

    parser.add_argument(
        '--auto-extract-speaker',
        action='store_true',
        help='Automatically extract dominant speaker from reference audio'
    )

    parser.add_argument(
        '--hf-token',
        help='HuggingFace authentication token (or use HF_TOKEN env variable)'
    )

    args = parser.parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate inputs
    if not Path(args.reference).exists():
        logger.error(f"Reference file not found: {args.reference}")
        sys.exit(1)

    if not Path(args.target).exists():
        logger.error(f"Target path not found: {args.target}")
        sys.exit(1)

    # Initialize and run pipeline
    try:
        pipeline = VoiceSearchPipeline(
            output_dir=args.output,
            similarity_threshold=args.threshold,
            window_size=args.window,
            hop_size=args.hop,
            auto_extract_speaker=args.auto_extract_speaker,
            hf_token=args.hf_token
        )

        report_path = pipeline.run(args.reference, args.target)

        logger.info("\nProcessing complete!")
        logger.info(f"Report: {report_path}")

    except KeyboardInterrupt:
        logger.warning("\nProcess interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\nError: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
