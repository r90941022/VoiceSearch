"""
Audio Extractor Module for Voice Search System

This module provides functionality to extract audio from video files using ffmpeg.
Supports batch processing and various video formats (mp4, avi, mkv, etc.).

Dependencies:
    - ffmpeg-python: Python bindings for FFmpeg
    - ffmpeg: Must be installed on the system
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Optional, Union
import ffmpeg


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AudioExtractor:
    """
    Extract audio from video files and convert to WAV format.

    Attributes:
        supported_formats (tuple): Supported video file extensions
        sample_rate (int): Output audio sample rate in Hz
        channels (int): Number of audio channels (1=mono, 2=stereo)
    """

    SUPPORTED_FORMATS = ('.mp4', '.avi', '.mkv', '.mov', '.flv', '.wmv', '.webm', '.m4v')

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        audio_codec: str = 'pcm_s16le'
    ):
        """
        Initialize the AudioExtractor.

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

    def extract_audio(
        self,
        video_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        overwrite: bool = False
    ) -> str:
        """
        Extract audio from a single video file and convert to WAV format.

        Args:
            video_path: Path to the input video file
            output_path: Path for the output audio file (optional).
                        If not provided, will use video filename with .wav extension
            overwrite: Whether to overwrite existing output file (default: False)

        Returns:
            str: Path to the extracted audio file

        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video format is not supported
            RuntimeError: If audio extraction fails
        """
        video_path = Path(video_path)

        # Validate input file
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if video_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported video format: {video_path.suffix}. "
                f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}"
            )

        # Determine output path
        if output_path is None:
            output_path = video_path.with_suffix('.wav')
        else:
            output_path = Path(output_path)

        # Check if output file already exists
        if output_path.exists() and not overwrite:
            logger.warning(f"Output file already exists: {output_path}")
            raise FileExistsError(
                f"Output file already exists: {output_path}. "
                "Use overwrite=True to replace it."
            )

        # Create output directory if it doesn't exist
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            logger.info(f"Extracting audio from: {video_path}")

            # Extract audio using ffmpeg
            stream = ffmpeg.input(str(video_path))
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

            logger.info(f"Successfully extracted audio to: {output_path}")
            return str(output_path)

        except ffmpeg.Error as e:
            error_msg = f"Failed to extract audio from {video_path}"
            if hasattr(e, 'stderr') and e.stderr:
                error_msg += f": {e.stderr.decode()}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

    def batch_extract(
        self,
        video_paths: List[Union[str, Path]],
        output_dir: Optional[Union[str, Path]] = None,
        overwrite: bool = False,
        continue_on_error: bool = True
    ) -> Dict[str, Dict[str, Union[str, bool, Optional[str]]]]:
        """
        Extract audio from multiple video files.

        Args:
            video_paths: List of paths to video files
            output_dir: Directory for output audio files (optional).
                       If not provided, audio files will be saved in the same
                       directory as their respective video files
            overwrite: Whether to overwrite existing output files (default: False)
            continue_on_error: Continue processing remaining files if one fails
                              (default: True)

        Returns:
            dict: Results dictionary with the following structure:
                {
                    'video_path': {
                        'success': bool,
                        'output_path': str or None,
                        'error': str or None
                    },
                    ...
                }
        """
        results = {}

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Starting batch extraction for {len(video_paths)} files")

        for i, video_path in enumerate(video_paths, 1):
            video_path = Path(video_path)
            video_key = str(video_path)

            logger.info(f"Processing file {i}/{len(video_paths)}: {video_path.name}")

            try:
                # Determine output path
                if output_dir:
                    output_path = output_dir / video_path.with_suffix('.wav').name
                else:
                    output_path = None

                # Extract audio
                output_file = self.extract_audio(
                    video_path=video_path,
                    output_path=output_path,
                    overwrite=overwrite
                )

                results[video_key] = {
                    'success': True,
                    'output_path': output_file,
                    'error': None
                }

            except Exception as e:
                logger.error(f"Failed to process {video_path}: {str(e)}")
                results[video_key] = {
                    'success': False,
                    'output_path': None,
                    'error': str(e)
                }

                if not continue_on_error:
                    logger.error("Stopping batch processing due to error")
                    break

        # Log summary
        success_count = sum(1 for r in results.values() if r['success'])
        fail_count = len(results) - success_count
        logger.info(
            f"Batch extraction complete. "
            f"Success: {success_count}, Failed: {fail_count}"
        )

        return results

    def extract_from_directory(
        self,
        input_dir: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        recursive: bool = False,
        overwrite: bool = False
    ) -> Dict[str, Dict[str, Union[str, bool, Optional[str]]]]:
        """
        Extract audio from all video files in a directory.

        Args:
            input_dir: Directory containing video files
            output_dir: Directory for output audio files (optional)
            recursive: Search for video files recursively in subdirectories
                      (default: False)
            overwrite: Whether to overwrite existing output files (default: False)

        Returns:
            dict: Results dictionary from batch_extract

        Raises:
            FileNotFoundError: If input directory doesn't exist
        """
        input_dir = Path(input_dir)

        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")

        if not input_dir.is_dir():
            raise ValueError(f"Not a directory: {input_dir}")

        # Find all video files
        video_files = []
        if recursive:
            for ext in self.SUPPORTED_FORMATS:
                video_files.extend(input_dir.rglob(f"*{ext}"))
        else:
            for ext in self.SUPPORTED_FORMATS:
                video_files.extend(input_dir.glob(f"*{ext}"))

        logger.info(f"Found {len(video_files)} video files in {input_dir}")

        if not video_files:
            logger.warning(f"No video files found in {input_dir}")
            return {}

        # Process all video files
        return self.batch_extract(
            video_paths=video_files,
            output_dir=output_dir,
            overwrite=overwrite
        )

    def get_audio_info(self, file_path: Union[str, Path]) -> Dict[str, any]:
        """
        Get audio stream information from a video or audio file.

        Args:
            file_path: Path to the video or audio file

        Returns:
            dict: Audio information including codec, sample_rate, channels, duration

        Raises:
            FileNotFoundError: If file doesn't exist
            RuntimeError: If no audio stream is found
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            probe = ffmpeg.probe(str(file_path))

            # Find audio stream
            audio_streams = [
                stream for stream in probe['streams']
                if stream['codec_type'] == 'audio'
            ]

            if not audio_streams:
                raise RuntimeError(f"No audio stream found in {file_path}")

            audio_stream = audio_streams[0]

            # Extract relevant information
            info = {
                'codec': audio_stream.get('codec_name'),
                'sample_rate': int(audio_stream.get('sample_rate', 0)),
                'channels': audio_stream.get('channels'),
                'channel_layout': audio_stream.get('channel_layout'),
                'duration': float(audio_stream.get('duration', 0)),
                'bit_rate': int(audio_stream.get('bit_rate', 0))
            }

            return info

        except ffmpeg.Error as e:
            error_msg = f"Failed to probe file {file_path}"
            if hasattr(e, 'stderr') and e.stderr:
                error_msg += f": {e.stderr.decode()}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e


def main():
    """Example usage of AudioExtractor."""
    # Example 1: Extract audio from a single video file
    extractor = AudioExtractor(sample_rate=16000, channels=1)

    # Single file extraction
    try:
        output_path = extractor.extract_audio(
            video_path="example_video.mp4",
            output_path="example_audio.wav",
            overwrite=True
        )
        print(f"Audio extracted to: {output_path}")
    except Exception as e:
        print(f"Error: {e}")

    # Example 2: Batch extraction
    video_files = [
        "video1.mp4",
        "video2.avi",
        "video3.mkv"
    ]

    results = extractor.batch_extract(
        video_paths=video_files,
        output_dir="output_audio",
        overwrite=True
    )

    for video, result in results.items():
        if result['success']:
            print(f"Success: {video} -> {result['output_path']}")
        else:
            print(f"Failed: {video} - {result['error']}")

    # Example 3: Extract from directory
    results = extractor.extract_from_directory(
        input_dir="videos",
        output_dir="audio_output",
        recursive=True,
        overwrite=False
    )


if __name__ == "__main__":
    main()
