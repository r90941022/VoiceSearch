# Voice Search - Complete Technical Documentation

This document contains the complete technical documentation for the Voice Search system.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Installation Guide](#2-installation-guide)
3. [Complete Usage Guide](#3-complete-usage-guide)
4. [Technical Architecture](#4-technical-architecture)
5. [Advanced Features](#5-advanced-features)
6. [Parameter Tuning](#6-parameter-tuning)
7. [Troubleshooting](#7-troubleshooting)
8. [Practical Examples](#8-practical-examples)
9. [API Reference](#9-api-reference)
10. [Performance and Optimization](#10-performance-and-optimization)

---

## 1. Project Overview

### 1.1 System Introduction

Voice Search is an intelligent voice search system that can find specific speaker's voice segments in large collections of audio files and videos. Simply provide a short voice sample of the target speaker, and the system will automatically identify and extract matching segments of the same person from all audio/video files.

### 1.2 Core Features

**Intelligent Voice Recognition**
- Uses deep learning voiceprint identification technology to accurately identify specific speakers
- 512-dimensional voiceprint feature vectors for high-precision matching

**Batch Search**
- Supports simultaneous search across large collections of audio and video files
- Automatically processes multiple audio/video formats

**Video Support**
- Automatically extracts audio from video formats like MP4, AVI, MKV
- Supports mainstream audio/video formats

**Automatic Speaker Extraction**
- Automatically extracts the dominant speaker from multi-person conversations
- Uses pyannote.audio Speaker Diarization 3.1

**Detailed Reports**
- Generates search reports in JSON format
- Includes timestamps, similarity scores, and statistics

**Automatic Segmentation**
- Automatically extracts and saves matching segments as independent audio files
- Supports segment merging and deduplication

### 1.3 Application Scenarios

**Media Production**
- Quickly find clips of specific people in large amounts of footage
- Automated editing workflows

**Content Moderation**
- Track specific speakers in audio/video content
- Content compliance checking

**Meeting Transcription**
- Extract specific person's speech from meeting recordings
- Automatically generate individual speech records

**Interview Organization**
- Automatically separate interviewee voices from interviews
- Quickly organize interview content

**Voice Data Management**
- Search for specific speakers in voice databases
- Build speaker indexing systems

### 1.4 Technical Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     Voice Search System                      │
└─────────────────────────────────────────────────────────────┘

┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Input Layer     │    │ Processing Layer │    │  Output Layer    │
└──────────────────┘    └──────────────────┘    └──────────────────┘

Reference Audio  →   Speaker Extraction   →   Clean Reference Audio
                       (Optional)
                         ↓
                    Voiceprint Feature    →   Feature Vector
                      Extraction
                         ↓
Target Audio/Video →  Audio Extraction    →   WAV Audio
                         ↓
                    Voiceprint Feature    →   Feature Vector Sequence
                      Extraction
                         ↓
Feature Vectors   →  Similarity Matching  →   Matched Segment List
(x2)                 (Sliding Window)
                         ↓
Matched Segments  →  Audio Segment        →   Independent Audio Files
                      Extraction
                         ↓
                    Report Generation     →   JSON Report
```

### 1.5 Core Modules

**1. dominant_speaker_extractor.py - Dominant Speaker Extraction**
- Function: Automatically identifies and extracts the person speaking the longest
- Technology: pyannote.audio Speaker Diarization 3.1
- Input: Audio file containing multi-person conversations
- Output: Clean single-speaker audio file + statistics report

**2. audio_extractor.py - Audio Extraction**
- Function: Extracts audio track from videos
- Technology: FFmpeg
- Supported formats: MP4, AVI, MKV, MOV, FLV, WMV, WebM
- Output: WAV format (16kHz, mono)

**3. voice_embedder.py - Voiceprint Feature Extraction**
- Function: Converts audio to voiceprint feature vectors
- Technology: pyannote/embedding (ResNet34, 512-dimensional)
- Model: wespeaker-voxceleb-resnet34-LM
- Output: 512-dimensional L2-normalized vector

**4. voice_matcher.py - Voice Matching Engine**
- Function: Uses sliding window to match voiceprint similarity
- Technology: Cosine Similarity
- Parameters: Window size (3 seconds), step size (0.5 seconds), threshold (0.75)
- Output: Matched segment list (timestamps + similarity scores)

**5. segment_extractor.py - Audio Segment Extraction**
- Function: Extracts and merges audio segments
- Technology: FFmpeg + pydub
- Features: Supports segment merging, fade in/out, deduplication

**6. main.py - Main Program**
- Function: Coordinates workflow of all modules
- Interface: Command line + Python API
- Features: Batch processing, progress tracking, error handling

---

## 2. Installation Guide

### 2.1 System Requirements

#### Hardware Requirements

**Minimum Configuration**
- CPU: Dual-core processor
- Memory: 4 GB RAM
- Storage: 5 GB available space
- Processing speed: ~1x real-time (10 minutes audio needs 10 minutes)

**Recommended Configuration**
- CPU: Quad-core or better processor
- Memory: 8 GB RAM or more
- GPU: NVIDIA GPU with CUDA support (4GB+ VRAM)
- Storage: 10 GB available space
- Processing speed: ~5-10x real-time (10 minutes audio needs 1-2 minutes)

#### Software Requirements

**Operating System**
- Linux (Ubuntu 18.04+, Debian 10+, CentOS 7+)
- macOS (10.14+)
- Windows 10/11

**Required Software**
- Python: 3.7, 3.8, 3.9, 3.10, 3.11
- FFmpeg: 4.0+ (required)
- pip: Latest version

**Optional Software**
- CUDA: 11.0+ (GPU acceleration)
- cuDNN: 8.0+ (GPU acceleration)
- Git: Version control

### 2.2 Installation Steps

#### Step 1: Install Python

**Linux (Ubuntu/Debian)**
```bash
# Check Python version
python3 --version

# If you need to install Python 3.9
sudo apt-get update
sudo apt-get install python3.9 python3.9-venv python3-pip
```

**macOS**
```bash
# Install using Homebrew
brew install python@3.9

# Or download official installer
# https://www.python.org/downloads/macos/
```

**Windows**
```bash
# Download official installer
# https://www.python.org/downloads/windows/

# Remember to check "Add Python to PATH" during installation
```

#### Step 2: Install FFmpeg

**Linux (Ubuntu/Debian)**
```bash
sudo apt-get update
sudo apt-get install ffmpeg

# Verify installation
ffmpeg -version
```

**Linux (CentOS/RHEL)**
```bash
# Enable EPEL repository
sudo yum install epel-release

# Install FFmpeg
sudo yum install ffmpeg ffmpeg-devel

# Verify installation
ffmpeg -version
```

**macOS**
```bash
# Using Homebrew
brew install ffmpeg

# Verify installation
ffmpeg -version
```

**Windows**
```bash
# Method 1: Using Chocolatey
choco install ffmpeg

# Method 2: Manual installation
# 1. Download FFmpeg: https://ffmpeg.org/download.html#build-windows
# 2. Extract to C:\ffmpeg
# 3. Add C:\ffmpeg\bin to system PATH

# Verify installation
ffmpeg -version
```

#### Step 3: Download Voice Search

```bash
# If using Git
git clone [repository_url]
cd VoiceSearch

# Or extract downloaded ZIP file
unzip VoiceSearch.zip
cd VoiceSearch
```

#### Step 4: Create Virtual Environment (Recommended)

```bash
# Linux/macOS
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

#### Step 5: Install Python Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt
```

**Installation contents**:
- torch, torchaudio (deep learning framework)
- pyannote.audio (voiceprint identification)
- ffmpeg-python (audio processing)
- pydub (audio manipulation)
- librosa (audio analysis)
- numpy (numerical computing)
- Other utility packages

**Estimated installation time**: 5-15 minutes (depending on network speed)

#### Step 6: Configure HuggingFace Token (Required)

The system uses pyannote.audio models which require HuggingFace authentication.

**1. Create HuggingFace Account**
- Visit https://huggingface.co/ and create a free account

**2. Generate Access Token**
- Go to https://huggingface.co/settings/tokens
- Click "New token"
- Name it (e.g., "VoiceSearch")
- **Important**: Check "Read access to contents of all public gated repos you can access"
- Click "Generate"
- Copy the token (starts with `hf_...`)

**3. Accept Model Licenses**

Visit the following model pages and click "Agree and access repository":
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0
- https://huggingface.co/pyannote/embedding
- https://huggingface.co/pyannote/speaker-diarization-community-1

**4. Set Environment Variable**

```bash
# Linux/macOS - Add to ~/.bashrc or ~/.zshrc
export HF_TOKEN="hf_your_token_here"

# Or set temporarily for current session
export HF_TOKEN="hf_your_token_here"

# Windows - Set permanently
setx HF_TOKEN "hf_your_token_here"

# Or set temporarily
set HF_TOKEN=hf_your_token_here
```

**5. Verify Token**

```bash
python3 -c "import os; print('Token set:', 'Yes' if os.environ.get('HF_TOKEN') else 'No')"
```

#### Step 7: Install GPU Support (Optional)

**Check if GPU is available**
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

**Install CUDA version of PyTorch**

If the above shows `CUDA available: False` but you have an NVIDIA GPU:

```bash
# Visit PyTorch official website to select appropriate version
# https://pytorch.org/get-started/locally/

# For example, CUDA 11.8
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

#### Step 7: Setup HuggingFace Token

Voice Search uses pyannote.audio pre-trained models, which require HuggingFace authentication.

**7.1 Register HuggingFace Account**

Visit: https://huggingface.co/join

**7.2 Get Access Token**

1. Log in to HuggingFace
2. Visit: https://huggingface.co/settings/tokens
3. Click "New token"
4. Select "Read" permission
5. Copy token (format: `hf_xxxxxxxxxx`)

**7.3 Accept Model License**

Visit the following pages and click "Agree and access repository":

1. https://huggingface.co/pyannote/speaker-diarization-3.1
2. https://huggingface.co/pyannote/embedding

**7.4 Set Environment Variable**

**Linux/macOS (temporary)**:
```bash
export HF_TOKEN="hf_xxxxxxxxxx"
```

**Linux/macOS (permanent)**:
```bash
# Add to ~/.bashrc or ~/.zshrc
echo 'export HF_TOKEN="hf_xxxxxxxxxx"' >> ~/.bashrc
source ~/.bashrc
```

**Windows (temporary)**:
```cmd
set HF_TOKEN=hf_xxxxxxxxxx
```

**Windows (permanent)**:
```cmd
# PowerShell (run as administrator)
[System.Environment]::SetEnvironmentVariable('HF_TOKEN', 'hf_xxxxxxxxxx', 'User')
```

### 2.3 Verify Installation

#### Quick Test

```bash
# Enter project directory
cd /home/user/hjchen/VoiceSearch

# Run test script
python main.py --help
```

If you see the help message, basic installation is successful!

#### Complete Test Script

Create `test_installation.py`:

```python
#!/usr/bin/env python3
import sys

def test_imports():
    """Test if all necessary modules can be imported"""
    print("Testing imports...")

    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False

    try:
        import torchaudio
        print(f"✓ torchaudio {torchaudio.__version__}")
    except ImportError as e:
        print(f"✗ torchaudio import failed: {e}")
        return False

    try:
        from pyannote.audio import Pipeline
        print(f"✓ pyannote.audio")
    except ImportError as e:
        print(f"✗ pyannote.audio import failed: {e}")
        return False

    try:
        import ffmpeg
        print(f"✓ ffmpeg-python")
    except ImportError as e:
        print(f"✗ ffmpeg-python import failed: {e}")
        return False

    try:
        from pydub import AudioSegment
        print(f"✓ pydub")
    except ImportError as e:
        print(f"✗ pydub import failed: {e}")
        return False

    try:
        import librosa
        print(f"✓ librosa {librosa.__version__}")
    except ImportError as e:
        print(f"✗ librosa import failed: {e}")
        return False

    try:
        import numpy as np
        print(f"✓ numpy {np.__version__}")
    except ImportError as e:
        print(f"✗ numpy import failed: {e}")
        return False

    return True

def test_ffmpeg():
    """Test if FFmpeg is installed"""
    print("\nTesting FFmpeg...")
    import subprocess

    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            text=True,
            check=True
        )
        version_line = result.stdout.split('\n')[0]
        print(f"✓ {version_line}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("✗ FFmpeg not found or not working")
        return False

def test_hf_token():
    """Test if HuggingFace token is set"""
    print("\nTesting HuggingFace token...")
    import os

    token = os.environ.get('HF_TOKEN')
    if token:
        print(f"✓ HF_TOKEN is set (length: {len(token)})")
        return True
    else:
        print("⚠ HF_TOKEN not set (required for speaker extraction)")
        print("  Set it with: export HF_TOKEN='your_token'")
        return False

def test_modules():
    """Test Voice Search modules"""
    print("\nTesting Voice Search modules...")

    try:
        from voice_embedder import VoiceEmbedder
        print("✓ voice_embedder")
    except ImportError as e:
        print(f"✗ voice_embedder import failed: {e}")
        return False

    try:
        from voice_matcher import VoiceMatcher
        print("✓ voice_matcher")
    except ImportError as e:
        print(f"✗ voice_matcher import failed: {e}")
        return False

    try:
        from dominant_speaker_extractor import DominantSpeakerExtractor
        print("✓ dominant_speaker_extractor")
    except ImportError as e:
        print(f"✗ dominant_speaker_extractor import failed: {e}")
        return False

    try:
        from audio_extractor import AudioExtractor
        print("✓ audio_extractor")
    except ImportError as e:
        print(f"✗ audio_extractor import failed: {e}")
        return False

    try:
        from segment_extractor import SegmentExtractor
        print("✓ segment_extractor")
    except ImportError as e:
        print(f"✗ segment_extractor import failed: {e}")
        return False

    return True

def main():
    print("="*60)
    print("Voice Search Installation Test")
    print("="*60)

    results = []

    results.append(("Dependencies", test_imports()))
    results.append(("FFmpeg", test_ffmpeg()))
    results.append(("HF Token", test_hf_token()))
    results.append(("Modules", test_modules()))

    print("\n" + "="*60)
    print("Test Results:")
    print("="*60)

    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:20} {status}")
        if not passed:
            all_passed = False

    print("="*60)

    if all_passed:
        print("\nAll tests passed! Installation successful.")
        print("\nNext steps:")
        print("1. Prepare reference voice sample (WAV file)")
        print("2. Run: python main.py --reference sample.wav --target video.mp4")
        return 0
    else:
        print("\nSome tests failed. Please check error messages above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
```

Run test:

```bash
python test_installation.py
```

### 2.4 Common Installation Issues

#### Issue 1: pip Installation Failed

**Error**: `ERROR: Could not find a version that satisfies the requirement...`

**Solution**:
```bash
# Upgrade pip
pip install --upgrade pip setuptools wheel

# Reinstall
pip install -r requirements.txt
```

#### Issue 2: PyTorch Installation Error

**Error**: `torch` installation failed or wrong version

**Solution**:
```bash
# Visit PyTorch official website for correct installation command
# https://pytorch.org/get-started/locally/

# For example, CPU version
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# For example, CUDA 11.8
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### Issue 3: FFmpeg Not Found

**Error**: `ffmpeg not found` or `FileNotFoundError: ffmpeg`

**Solution**:

**Linux**:
```bash
# Check if installed
which ffmpeg

# If not, install
sudo apt-get install ffmpeg
```

**macOS**:
```bash
# Check if installed
which ffmpeg

# If not, install using Homebrew
brew install ffmpeg
```

**Windows**:
```bash
# Check if in PATH
where ffmpeg

# If not, add FFmpeg bin directory to system PATH
# Or reinstall FFmpeg
```

#### Issue 4: HuggingFace Authentication Failed

**Error**: `401 Unauthorized` or `HuggingFace authentication token required`

**Solution**:
1. Confirm you have registered HuggingFace account
2. Confirm you have obtained Access Token
3. Confirm you have accepted model licenses (speaker-diarization-3.1 and embedding)
4. Set environment variable: `export HF_TOKEN="your_token"`
5. Restart terminal

#### Issue 5: CUDA Not Available

**Error**: `CUDA available: False` but you have NVIDIA GPU

**Solution**:
```bash
# 1. Check NVIDIA driver
nvidia-smi

# 2. Install CUDA version of PyTorch
pip uninstall torch torchaudio
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. Verify
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 3. Complete Usage Guide

### 3.1 Basic Concepts

#### What is Voice Search?

Voice Search is a voice search system that can:
1. Accept a **reference voice sample** (the voice of the person you want to find)
2. Search in large collections of **target audio/video files**
3. Find all **segments** containing the same person's voice
4. Automatically extract and save these segments

#### Core Workflow

```
┌─────────────────┐
│  Reference Voice │  You provide: 3-30 seconds of voice
└─────────────────┘
         ↓
    [Extract Voiceprint]  System analyzes: Extract voiceprint features
         ↓
┌─────────────────┐
│  Target Files   │  Can be: Audio, video, directory
└─────────────────┘
         ↓
    [Scan Segments]       System searches: Sliding window matching
         ↓
┌─────────────────┐
│ Matched Segments│  System output: All found segments
└─────────────────┘
```

#### Key Terms

- **Reference Audio**: Sample containing target speaker's voice
- **Target Files**: Audio or video files to search
- **Voiceprint (Embedding)**: 512-dimensional voice feature vector
- **Similarity**: Score between 0-1, higher means more similar
- **Threshold**: Minimum similarity to be considered same person
- **Sliding Window**: Method of scanning segment by segment

### 3.2 Command Line Usage

#### Basic Syntax

```bash
python main.py --reference <reference_audio> --target <target> [options...]
```

#### Simplest Usage

```bash
# Search in single video
python main.py --reference speaker.wav --target video.mp4

# Search in all files in directory
python main.py --reference speaker.wav --target videos/
```

#### Complete Parameter Description

**Required Parameters**

| Parameter | Short | Description | Example |
|-----|------|------|------|
| `--reference` | `-r` | Reference voice sample path | `--reference speaker.wav` |
| `--target` | `-t` | Target file or directory | `--target videos/` |

**Optional Parameters**

| Parameter | Default | Description | Example |
|-----|--------|------|------|
| `--output` / `-o` | `output` | Output directory | `--output results/` |
| `--threshold` | `0.75` | Similarity threshold (0-1) | `--threshold 0.8` |
| `--window` | `3.0` | Window size (seconds) | `--window 2.5` |
| `--hop` | `0.5` | Window step size (seconds) | `--hop 0.25` |
| `--auto-extract-speaker` | - | Auto extract dominant speaker | `--auto-extract-speaker` |
| `--hf-token` | - | HuggingFace token | `--hf-token hf_xxx` |
| `--verbose` / `-v` | - | Verbose logging | `--verbose` |

#### Common Examples

**Example 1: Basic Search**
```bash
python main.py \
  --reference my_voice.wav \
  --target interview.mp4
```

**Example 2: Batch Search Directory**
```bash
python main.py \
  --reference speaker_sample.wav \
  --target /path/to/videos/ \
  --output search_results/
```

**Example 3: Use Auto Speaker Extraction**
```bash
# Reference audio contains multiple speakers, auto extract dominant speaker
python main.py \
  --reference noisy_interview.wav \
  --target target_videos/ \
  --auto-extract-speaker
```

**Example 4: High Precision Search**
```bash
# Increase threshold, only keep highly similar matches
python main.py \
  --reference speaker.wav \
  --target videos/ \
  --threshold 0.85 \
  --verbose
```

**Example 5: High Speed Search**
```bash
# Increase step size, faster processing (may miss short segments)
python main.py \
  --reference speaker.wav \
  --target large_video.mp4 \
  --hop 1.0 \
  --window 4.0
```

**Example 6: Full Configuration**
```bash
export HF_TOKEN="hf_xxxxxxxxxxxxx"

python main.py \
  --reference interview_sample.wav \
  --target /media/videos/ \
  --output /results/search_20241004/ \
  --threshold 0.75 \
  --window 3.0 \
  --hop 0.5 \
  --auto-extract-speaker \
  --verbose
```

### 3.3 Python API Usage

#### Basic Usage

```python
from main import VoiceSearchPipeline

# Initialize system
pipeline = VoiceSearchPipeline(
    output_dir="results",
    similarity_threshold=0.75
)

# Execute search
report_path = pipeline.run(
    reference_file="speaker.wav",
    target="video.mp4"
)

print(f"Search complete! Report: {report_path}")
```

#### Full Configuration

```python
from main import VoiceSearchPipeline

pipeline = VoiceSearchPipeline(
    output_dir="search_results",          # Output directory
    similarity_threshold=0.75,            # Similarity threshold
    window_size=3.0,                      # Window size (seconds)
    hop_size=0.5,                         # Window step size (seconds)
    auto_extract_speaker=True,            # Enable auto speaker extraction
    hf_token="hf_xxxxxxxxxxxxx"           # HuggingFace token
)

report_path = pipeline.run(
    reference_file="reference.wav",
    target="target_videos/"
)
```

#### Batch Processing

```python
from main import VoiceSearchPipeline

# Initialize once, reuse
pipeline = VoiceSearchPipeline(
    output_dir="batch_results",
    auto_extract_speaker=True
)

# Process multiple reference audio files
references = [
    "person1.wav",
    "person2.wav",
    "person3.wav"
]

target_dir = "video_collection/"

for ref in references:
    print(f"\nProcessing {ref}...")
    try:
        report = pipeline.run(ref, target_dir)
        print(f"✓ Complete: {report}")
    except Exception as e:
        print(f"✗ Failed: {e}")
```

#### Error Handling

```python
from main import VoiceSearchPipeline
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)

pipeline = VoiceSearchPipeline()

try:
    report = pipeline.run("reference.wav", "target.mp4")
    print(f"Success! Report: {report}")

except FileNotFoundError as e:
    print(f"File not found: {e}")

except RuntimeError as e:
    print(f"Processing failed: {e}")

except Exception as e:
    print(f"Unexpected error: {e}")
```

### 3.4 Feature Modules

Voice Search's individual modules can also be used separately.

#### Module 1: Dominant Speaker Extraction

```python
from dominant_speaker_extractor import DominantSpeakerExtractor

# Initialize
extractor = DominantSpeakerExtractor()

# Auto extract dominant speaker
output_path, statistics = extractor.extract_dominant_speaker(
    audio_path="interview.wav",
    output_path="main_speaker.wav"
)

# View statistics
for speaker_id, stats in statistics.items():
    print(f"{speaker_id}: {stats.total_duration:.2f}s ({stats.percentage:.1f}%)")
```

**View All Speakers**:
```python
# First perform speaker diarization
segments = extractor.perform_diarization("audio.wav")
statistics = extractor.get_speaker_statistics(segments)

# Display all speakers
for speaker_id, stats in statistics.items():
    print(f"{speaker_id}:")
    print(f"  Duration: {stats.total_duration:.2f}s")
    print(f"  Segments: {stats.num_segments}")
    print(f"  Percentage: {stats.percentage:.1f}%")
```

**Manually Select Specific Speaker**:
```python
# Extract specified speaker
extractor.extract_specific_speaker(
    audio_path="meeting.wav",
    speaker_id="SPEAKER_01",  # Specify which to extract
    output_path="speaker_01.wav",
    segments=segments  # Reuse previous results
)
```

#### Module 2: Audio Extraction

```python
from audio_extractor import AudioExtractor

# Initialize
extractor = AudioExtractor(
    sample_rate=16000,  # 16kHz
    channels=1          # Mono
)

# Extract audio from video
audio_path = extractor.extract_audio(
    video_path="video.mp4",
    output_path="audio.wav"
)

# Batch extraction
results = extractor.batch_extract(
    video_paths=["video1.mp4", "video2.mp4"],
    output_dir="audio_files/"
)

# Extract from directory
results = extractor.extract_from_directory(
    input_dir="videos/",
    output_dir="audio_files/",
    recursive=True  # Recursively search subdirectories
)
```

#### Module 3: Voiceprint Feature Extraction

```python
from voice_embedder import VoiceEmbedder

# Initialize
embedder = VoiceEmbedder()

# Extract single audio file's voiceprint
embedding = embedder.extract_embedding("speaker.wav")
print(f"Embedding shape: {embedding.shape}")  # (512,)

# Batch extraction
embeddings = embedder.extract_embeddings_batch([
    "audio1.wav",
    "audio2.wav",
    "audio3.wav"
])

# Compare similarity
emb1 = embedder.extract_embedding("person1.wav")
emb2 = embedder.extract_embedding("person2.wav")

similarity = VoiceEmbedder.cosine_similarity(emb1, emb2)
print(f"Similarity: {similarity:.4f}")

if similarity > 0.75:
    print("Likely the same person")
else:
    print("Likely different people")
```

#### Module 4: Voice Matching

```python
from voice_matcher import VoiceMatcher
from voice_embedder import VoiceEmbedder

# Initialize
embedder = VoiceEmbedder()
matcher = VoiceMatcher(
    similarity_threshold=0.75,
    window_size=3.0,
    hop_size=0.5
)

# Extract reference voiceprint
reference_emb = embedder.extract_embedding("reference.wav")

# Extract target voiceprint sequence
target_embs = embedder.extract_embeddings_batch([
    "target_segment_1.wav",
    "target_segment_2.wav",
    # ... more segments
])

# Execute matching
matches = matcher.match(
    reference_embedding=reference_emb,
    target_embeddings=target_embs,
    embeddings_per_second=1.0
)

# View results
for match in matches:
    print(f"Match: {match.start_time:.2f}s - {match.end_time:.2f}s "
          f"(similarity: {match.similarity_score:.4f})")
```

#### Module 5: Audio Segment Extraction

```python
from segment_extractor import SegmentExtractor, TimeSegment

# Initialize
extractor = SegmentExtractor()

# Extract single segment
extractor.extract_segment(
    audio_path="full_audio.wav",
    start_time=30.0,
    end_time=45.5,
    output_path="segment.wav"
)

# Extract multiple segments
segments = [
    TimeSegment(10.0, 20.0, label="seg1"),
    TimeSegment(30.0, 45.0, label="seg2"),
    TimeSegment(60.0, 75.0, label="seg3")
]

extractor.extract_multiple_segments(
    audio_path="full_audio.wav",
    segments=segments,
    output_dir="segments/",
    naming_template="{label}.wav"
)

# Merge overlapping segments
overlapping = [
    TimeSegment(10.0, 20.0),
    TimeSegment(18.0, 30.0),  # Overlaps with previous
    TimeSegment(50.0, 60.0)   # Independent
]

merged = extractor.merge_overlapping_segments(overlapping, min_gap=1.0)
# Result: 2 segments (first two merged)
```

### 3.5 Output Files Description

#### Directory Structure

```
output/
├── clean_reference/                      # Clean reference audio
│   ├── clean_speaker.wav
│   └── clean_speaker_statistics.json
├── matched_segments/                     # Matched segments
│   ├── video1_segment_1_00m15s-00m23s.wav
│   ├── video1_segment_2_01m45s-02m03s.wav
│   └── video2_segment_1_00m30s-00m51s.wav
├── reports/                              # JSON reports
│   └── voice_search_report_20241004_153022.json
└── voice_search.log                     # Execution log
```

#### Report Format (JSON)

```json
{
  "timestamp": "2024-10-04T15:30:22.123456",
  "reference_file": "speaker.wav",
  "configuration": {
    "similarity_threshold": 0.75,
    "window_size": 3.0,
    "hop_size": 0.5
  },
  "results": [
    {
      "file": "video1.mp4",
      "status": "success",
      "matches": [
        {
          "start_time": 15.5,
          "end_time": 23.8,
          "duration": 8.3,
          "similarity_score": 0.8456
        }
      ],
      "extracted_segments": [
        "video1_segment_1_15.5s-23.8s.wav"
      ],
      "statistics": {
        "total_matches": 5,
        "total_duration": 45.2,
        "average_similarity": 0.8234
      }
    }
  ],
  "summary": {
    "total_files_processed": 10,
    "files_with_matches": 7,
    "total_matches": 32,
    "total_match_duration": 245.6
  }
}
```

---

## 4. Technical Architecture

### 4.1 Overall Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Voice Search System                       │
│                         (VoiceSearchPipeline)                    │
└─────────────────────────────────────────────────────────────────┘
                                  │
                ┌─────────────────┼─────────────────┐
                │                 │                 │
                ▼                 ▼                 ▼
┌───────────────────┐  ┌───────────────────┐  ┌──────────────────┐
│  Input Module     │  │ Processing Module │  │  Output Module   │
└───────────────────┘  └───────────────────┘  └──────────────────┘
        │                       │                      │
        ▼                       ▼                      ▼
┌───────────────────┐  ┌───────────────────┐  ┌──────────────────┐
│ - audio_extractor │  │ - voice_embedder  │  │ - segment_       │
│ - dominant_       │  │ - voice_matcher   │  │   extractor      │
│   speaker_        │  │                   │  │ - report_        │
│   extractor       │  │                   │  │   generator      │
└───────────────────┘  └───────────────────┘  └──────────────────┘
```

### 4.2 Layered Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Application Layer                      │
│                   (main.py - CLI/API)                     │
└──────────────────────────────────────────────────────────┘
                            ↓
┌──────────────────────────────────────────────────────────┐
│                     Business Logic Layer                  │
│              (VoiceSearchPipeline - Orchestration)        │
└──────────────────────────────────────────────────────────┘
                            ↓
┌──────────────────────────────────────────────────────────┐
│                      Service Layer                        │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐    │
│  │ Speaker │  │  Voice  │  │  Voice  │  │ Segment │    │
│  │Extract  │  │ Embedder│  │ Matcher │  │Extract  │    │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘    │
└──────────────────────────────────────────────────────────┘
                            ↓
┌──────────────────────────────────────────────────────────┐
│                    Infrastructure Layer                   │
│         (FFmpeg, PyTorch, pyannote.audio, etc.)          │
└──────────────────────────────────────────────────────────┘
```

### 4.3 Complete Data Flow

```
[Input]
  ↓
Reference Audio (may contain multiple speakers)
  ↓
[Module 1: DominantSpeakerExtractor] (Optional)
  ├─ Speaker diarization
  ├─ Statistical analysis
  └─ Extract dominant speaker
  ↓
Clean reference audio
  ↓
[Module 2: VoiceEmbedder]
  ├─ Load audio
  ├─ Preprocess (resample, normalize)
  ├─ Model inference
  └─ L2 normalization
  ↓
Reference voiceprint vector (512-dim)
  ↓
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ↓
Target audio/video
  ↓
[Module 3: AudioExtractor] (if video)
  └─ FFmpeg extract audio
  ↓
Target audio (WAV)
  ↓
[Module 4: VoiceEmbedder]
  └─ Extract voiceprint sequence
  ↓
Target voiceprint vector sequence (n × 512-dim)
  ↓
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ↓
[Module 5: VoiceMatcher]
  ├─ Sliding window scan
  ├─ Calculate similarity
  ├─ Threshold filtering
  └─ Merge segments
  ↓
Matched segment list (timestamps + scores)
  ↓
[Module 6: SegmentExtractor]
  ├─ Extract audio segments
  └─ Save as independent files
  ↓
[Output]
  ├─ Matched segment WAV files
  ├─ JSON report
  └─ Statistics
```

### 4.4 Core Algorithms

#### Voiceprint Recognition Principle

1. **Audio Preprocessing**: Resample to 16kHz, convert to mono
2. **Feature Extraction**: Use ResNet34 to extract 512-dim voiceprint vectors
3. **Normalization**: L2 normalization, making vector length 1
4. **Similarity Calculation**: Use Cosine Similarity for comparison

#### Sliding Window Algorithm

```python
# Pseudocode
for window_start in range(0, audio_duration, hop_size):
    window_end = window_start + window_size
    window_embedding = extract_embedding(audio[window_start:window_end])
    similarity = cosine_similarity(reference_embedding, window_embedding)

    if similarity > threshold:
        matched_segments.append((window_start, window_end, similarity))

# Merge overlapping segments
merged_segments = merge_overlapping_segments(matched_segments)
```

#### Speaker Diarization Process

```python
# Pseudocode
diarization = model.diarize(audio)  # Output: [(start, end, speaker_id), ...]

speaker_times = {}
for segment in diarization:
    speaker_id = segment.speaker_id
    duration = segment.end - segment.start
    speaker_times[speaker_id] += duration

dominant_speaker = max(speaker_times, key=speaker_times.get)
```

### 4.5 Technology Selection

#### Deep Learning Framework

**PyTorch** (Reasons for selection)
- pyannote.audio is based on PyTorch
- Dynamic computation graph, easy to debug
- Good CUDA acceleration support
- Rich pre-trained models

#### Audio Processing

**FFmpeg** (Reasons for selection)
- Supports all mainstream audio/video formats
- High performance
- Simple command line interface
- Widely used, stable and reliable

**pydub** (Reasons for selection)
- Python-friendly API
- Simplifies audio segment operations
- Supports effects like fade in/out

**librosa** (Reasons for selection)
- Professional audio analysis tool
- Convenient resampling and format conversion
- Well integrated with machine learning workflows

#### Voiceprint Recognition Model

**pyannote/embedding** (Reasons for selection)
- State-of-the-art performance
- Trained on VoxCeleb, strong generalization
- 512-dim embedding (standard)
- Continuously maintained and updated

**pyannote/speaker-diarization-3.1** (Reasons for selection)
- Industry-leading speaker diarization accuracy
- Supports arbitrary number of speakers
- End-to-end processing
- GPU acceleration

---

## 5. Advanced Features

### 5.1 Automatic Speaker Extraction

#### Feature Description

Automatically identifies and extracts the person speaking the longest from multi-speaker audio files.

#### Use Cases

- Reference audio contains multiple speakers (interviews, conversations, meetings)
- Reference audio has background conversations or noise
- Want highest matching accuracy

#### Command Line Usage

```bash
# Basic usage
python main.py --reference noisy_interview.wav --target videos/ --auto-extract-speaker

# Full example
export HF_TOKEN="your_huggingface_token"

python main.py \
  --reference interview_with_multiple_speakers.wav \
  --target /path/to/video/files/ \
  --auto-extract-speaker \
  --threshold 0.75 \
  --output results/
```

#### Python API Usage

```python
from main import VoiceSearchPipeline

# Initialize pipeline and enable auto extraction
pipeline = VoiceSearchPipeline(
    output_dir="output",
    auto_extract_speaker=True,  # Enable auto extraction
    hf_token="your_token"  # Or use HF_TOKEN environment variable
)

# Execute search (will automatically extract dominant speaker)
report = pipeline.run(
    reference_file="noisy_reference.wav",
    target="target_videos/"
)
```

#### Step-by-Step Usage

```python
from dominant_speaker_extractor import DominantSpeakerExtractor
from voice_embedder import VoiceEmbedder

# Step 1: Extract dominant speaker
extractor = DominantSpeakerExtractor()
clean_reference, statistics = extractor.extract_dominant_speaker(
    audio_path="noisy_reference.wav",
    output_path="clean_reference.wav"
)

print(f"Extracted dominant speaker duration: {statistics[...].total_duration}s")

# Step 2: Use clean reference audio for voice search
pipeline = VoiceSearchPipeline()
report = pipeline.run(
    reference_file=clean_reference,  # Use clean reference
    target="target_videos/"
)
```

#### View All Speakers

```python
from dominant_speaker_extractor import DominantSpeakerExtractor

extractor = DominantSpeakerExtractor()

# First perform speaker diarization
segments = extractor.perform_diarization("audio.wav")
statistics = extractor.get_speaker_statistics(segments)

# Display all speakers
for speaker_id, stats in statistics.items():
    print(f"{speaker_id}:")
    print(f"  Duration: {stats.total_duration:.2f}s")
    print(f"  Segments: {stats.num_segments}")
    print(f"  Percentage: {stats.percentage:.1f}%")
```

#### Manually Select Speaker

```python
# Extract specified speaker
extractor.extract_specific_speaker(
    audio_path="audio.wav",
    speaker_id="SPEAKER_01",  # Specify which speaker to extract
    output_path="speaker_01.wav",
    segments=segments
)

# Then use this audio for search
pipeline = VoiceSearchPipeline(auto_extract_speaker=False)
pipeline.run("speaker_01.wav", "targets/")
```

#### Output Structure

After enabling auto extraction:

```
output/
├── clean_reference/              # Clean reference audio
│   ├── clean_interview.wav       # Extracted dominant speaker audio
│   └── clean_interview_statistics.json  # Speaker statistics
├── matched_segments/              # Matched segments
├── reports/                       # Search reports
└── voice_search.log              # Execution log
```

### 5.2 Batch Processing

#### Process Multiple Reference Audio Files

```python
from main import VoiceSearchPipeline

pipeline = VoiceSearchPipeline(
    auto_extract_speaker=True,
    output_dir="batch_results"
)

references = ["person1.wav", "person2.wav", "person3.wav"]
targets = "video_collection/"

for ref in references:
    print(f"Processing {ref}...")
    report = pipeline.run(
        reference_file=ref,
        target=targets
    )
    print(f"Report: {report}")
```

#### Process Multiple Target Files

```python
import os
from main import VoiceSearchPipeline

pipeline = VoiceSearchPipeline()

# Get all video files
video_files = [
    f for f in os.listdir("videos/")
    if f.endswith(('.mp4', '.avi', '.mkv'))
]

for video in video_files:
    try:
        report = pipeline.run(
            reference_file="reference.wav",
            target=f"videos/{video}"
        )
        print(f"✓ Processed: {video}")
    except Exception as e:
        print(f"✗ Failed: {video} - {e}")
```

### 5.3 Voice Database Management

#### Build Speaker Database

```python
from voice_embedder import VoiceEmbedder
import numpy as np
import pickle

# Step 1: Build database
embedder = VoiceEmbedder()

database = {
    'embeddings': [],
    'metadata': []
}

audio_files = [
    ("audio_001.wav", {"speaker": "John Doe", "date": "2024-01-01"}),
    ("audio_002.wav", {"speaker": "Jane Smith", "date": "2024-01-02"}),
    # ... thousands of files
]

for audio_file, metadata in audio_files:
    embedding = embedder.extract_embedding(audio_file)
    database['embeddings'].append(embedding)
    database['metadata'].append({
        'file': audio_file,
        **metadata
    })

# Save database
with open('voice_database.pkl', 'wb') as f:
    pickle.dump(database, f)
```

#### Query Database

```python
# Load database
with open('voice_database.pkl', 'rb') as f:
    database = pickle.load(f)

# Extract query voice
query_embedding = embedder.extract_embedding("query_voice.wav")

# Calculate all similarities
similarities = [
    VoiceEmbedder.cosine_similarity(query_embedding, emb)
    for emb in database['embeddings']
]

# Find top 10 most similar
top_indices = np.argsort(similarities)[-10:][::-1]

print("Most similar recordings:")
for idx in top_indices:
    meta = database['metadata'][idx]
    sim = similarities[idx]
    print(f"  {meta['file']}: {meta['speaker']} "
          f"(similarity: {sim:.4f})")
```

---

## 6. Parameter Tuning

### 6.1 Similarity Threshold

#### Purpose
Determines what degree of similarity is considered the same person

#### Recommended Values

| Threshold | Precision | Recall | Use Case |
|------|------|--------|---------|
| 0.85-0.95 | Very High | Low | Legal evidence, high precision requirements |
| 0.75-0.85 | High | Medium | General search (default) |
| 0.65-0.75 | Medium | High | Initial screening, poor audio quality |
| < 0.65 | Low | Very High | Loose search, may have false positives |

#### Adjustment Examples

```bash
# High precision (fewer false positives)
python main.py --reference ref.wav --target video.mp4 --threshold 0.85

# High recall (fewer false negatives)
python main.py --reference ref.wav --target video.mp4 --threshold 0.65
```

### 6.2 Window Size

#### Purpose
Length of audio analyzed each time

#### Recommended Values

| Window Size | Advantages | Disadvantages | Use For |
|---------|------|------|------|
| 2.0-2.5s | Precise positioning | High computation, may be unstable | Short conversations |
| 3.0-4.0s | Balanced | - | General use (default 3.0) |
| 4.5-6.0s | High stability | Less precise positioning | Long speeches |

#### Adjustment Examples

```python
# Short conversations, need precise timestamps
pipeline = VoiceSearchPipeline(window_size=2.5)

# Long speeches, pursue stability
pipeline = VoiceSearchPipeline(window_size=5.0)
```

### 6.3 Window Step Size (hop_size)

#### Purpose
Distance the window moves

#### Recommended Values

| Step Size | Processing Speed | Miss Risk | Use For |
|------|---------|---------|------|
| 0.25s | Slow | Very Low | Fine search |
| 0.5s | Medium | Low | General use (default) |
| 1.0s | Fast | Medium | Quick screening |
| 2.0s+ | Very Fast | High | Initial scan |

#### Adjustment Examples

```python
# Fine search (don't miss short segments)
pipeline = VoiceSearchPipeline(hop_size=0.25)

# Quick search (large number of files)
pipeline = VoiceSearchPipeline(hop_size=1.0)
```

### 6.4 Combination Strategies

#### High Precision Configuration
```python
pipeline = VoiceSearchPipeline(
    similarity_threshold=0.85,  # High threshold
    window_size=3.0,             # Standard window
    hop_size=0.25                # Small step size
)
```

#### High Speed Configuration
```python
pipeline = VoiceSearchPipeline(
    similarity_threshold=0.75,  # Standard threshold
    window_size=4.0,             # Large window
    hop_size=1.0                 # Large step size
)
```

#### Balanced Configuration (Default)
```python
pipeline = VoiceSearchPipeline(
    similarity_threshold=0.75,
    window_size=3.0,
    hop_size=0.5
)
```

---

## 7. Troubleshooting

### 7.1 Installation Issues

#### Issue: FFmpeg Not Found

**Error**: `ffmpeg not found`

**Solution**:
```bash
# Linux
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Download and install from https://ffmpeg.org/download.html
```

#### Issue: HuggingFace Authentication Failed

**Error**: `HuggingFace authentication token required` or `403 Forbidden`

**Solution**:
1. **Get token**: https://huggingface.co/settings/tokens
   - Create new token with "Read access to contents of all public gated repos you can access"
2. **Accept ALL required model licenses**:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
   - https://huggingface.co/pyannote/embedding
   - https://huggingface.co/pyannote/speaker-diarization-community-1
3. **Set environment variable**:
   ```bash
   export HF_TOKEN="your_token_here"
   ```
4. **Verify token is set**:
   ```bash
   echo $HF_TOKEN
   ```

**Note**: It may take a few minutes for permissions to propagate after accepting licenses.

#### Issue: CUDA Out of Memory

**Error**: `CUDA out of memory`

**Solution**:
```python
# Force CPU usage
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
```

### 7.2 Usage Issues

#### Issue: No Matches or Too Few Matches

**Possible Causes**:
1. Threshold set too high
2. Poor reference audio quality
3. Target files don't contain this speaker

**Solutions**:
```bash
# 1. Lower threshold
python main.py --reference ref.wav --target video.mp4 --threshold 0.65

# 2. Use better reference audio
python main.py --reference better_ref.wav --target video.mp4 --auto-extract-speaker
```

#### Issue: Too Many False Positives

**Possible Causes**:
1. Threshold set too low
2. Reference audio contains multiple speakers
3. Background noise interference

**Solutions**:
```bash
# 1. Increase threshold
python main.py --reference ref.wav --target video.mp4 --threshold 0.85

# 2. Use auto extraction
python main.py --reference ref.wav --target video.mp4 --auto-extract-speaker
```

#### Issue: Processing Too Slow

**Solutions**:
```python
# 1. Use GPU
# Check CUDA available: python -c "import torch; print(torch.cuda.is_available())"

# 2. Increase step size
pipeline = VoiceSearchPipeline(hop_size=1.0)

# 3. Batch processing
# Process multiple files at once, reuse model loading time
```

#### Issue: Out of Memory

**Solutions**:
```python
# Force CPU usage (when GPU memory insufficient)
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

# Or process shorter audio files
# Split long audio into multiple short segments for processing
```

#### Issue: Extracted Wrong Speaker

**Reason**: System extracts the person speaking the longest

**Solution**: Use manual mode to specify speaker
```python
from dominant_speaker_extractor import DominantSpeakerExtractor

extractor = DominantSpeakerExtractor()
segments = extractor.perform_diarization("audio.wav")
stats = extractor.get_speaker_statistics(segments)

# View all speakers
for speaker_id, s in stats.items():
    print(f"{speaker_id}: {s.total_duration}s")

# Specify which speaker to extract
extractor.extract_specific_speaker(
    "audio.wav",
    speaker_id="SPEAKER_01",  # Specify
    output_path="output.wav",
    segments=segments
)
```

---

## 8. Practical Examples

### 8.1 Scenario 1: Media Production - Quickly Find Actor Clips

**Requirement**: Find all clips of specific actor from large amount of footage

```bash
# Prepare actor's voice sample
# actor_voice.wav (10-30 seconds of clear recording)

# Search all footage
python main.py \
  --reference actor_voice.wav \
  --target raw_footage/ \
  --threshold 0.8 \
  --output actor_segments/ \
  --verbose

# Result: actor_segments/matched_segments/ contains all matched clips
```

### 8.2 Scenario 2: Meeting Transcription - Extract Specific Person's Speech

**Requirement**: Extract all speech of a specific manager from long meeting recordings

```python
from main import VoiceSearchPipeline

# Use manager's voice sample (can be extracted from previous meetings)
pipeline = VoiceSearchPipeline(
    similarity_threshold=0.75,
    auto_extract_speaker=True  # Auto filter out others
)

# Process all meeting recordings
meetings = [
    "meeting_2024_01.wav",
    "meeting_2024_02.wav",
    "meeting_2024_03.wav"
]

for meeting in meetings:
    report = pipeline.run(
        reference_file="manager_voice.wav",
        target=meeting
    )
    print(f"Processing complete: {meeting}")

# Result: Manager's speech segments from each meeting are extracted
```

### 8.3 Scenario 3: Interview Organization - Separate Interviewee Responses

**Requirement**: Automatically extract interviewee responses from interview recordings (exclude interviewer)

```bash
# Method 1: If interviewee speaks more, directly use auto extraction
python main.py \
  --reference interview_recording.wav \
  --target interview_recording.wav \
  --auto-extract-speaker \
  --output interviewee_responses/

# Result: Automatically identifies and extracts person speaking most (usually interviewee)
```

```python
# Method 2: Manually select interviewee
from dominant_speaker_extractor import DominantSpeakerExtractor

extractor = DominantSpeakerExtractor()

# First view all speakers
segments = extractor.perform_diarization("interview.wav")
stats = extractor.get_speaker_statistics(segments)

for speaker_id, s in stats.items():
    print(f"{speaker_id}: {s.total_duration:.2f}s, {s.num_segments} segments")

# Assuming SPEAKER_01 is interviewee, extract their voice
extractor.extract_specific_speaker(
    "interview.wav",
    speaker_id="SPEAKER_01",
    output_path="interviewee.wav",
    segments=segments
)

# Now use this clean audio as reference to search in other interviews
```

### 8.4 Scenario 4: Content Moderation - Track Specific Speaker

**Requirement**: Search whether audio/video content library contains specific person's voice

```python
from main import VoiceSearchPipeline
import json

# Initialize
pipeline = VoiceSearchPipeline(
    similarity_threshold=0.80,  # High threshold ensures accuracy
    auto_extract_speaker=True
)

# Read content library
content_library = [
    "content_001.mp4",
    "content_002.mp4",
    # ... thousands of files
]

target_speaker = "target_person.wav"
flagged_content = []

for content_file in content_library:
    report_path = pipeline.run(target_speaker, content_file)

    # Read report
    with open(report_path) as f:
        report = json.load(f)

    # Check if there are matches
    if report['summary']['total_matches'] > 0:
        flagged_content.append({
            'file': content_file,
            'matches': report['summary']['total_matches'],
            'duration': report['summary']['total_match_duration']
        })
        print(f"Match found: {content_file}")

# Output content that needs review
print(f"\n{len(flagged_content)} files need review")
```

### 8.5 Scenario 5: Voice Database Management

See Section 5.3 for complete examples.

---

## 9. API Reference

### 9.1 VoiceSearchPipeline

Main system interface class.

#### Initialization

```python
VoiceSearchPipeline(
    output_dir: str = "output",
    similarity_threshold: float = 0.75,
    window_size: float = 3.0,
    hop_size: float = 0.5,
    auto_extract_speaker: bool = False,
    hf_token: str = None
)
```

**Parameters**:
- `output_dir`: Output directory path
- `similarity_threshold`: Similarity threshold (0-1)
- `window_size`: Sliding window size (seconds)
- `hop_size`: Sliding window step size (seconds)
- `auto_extract_speaker`: Whether to enable auto speaker extraction
- `hf_token`: HuggingFace authentication token

#### run()

Execute complete voice search process.

```python
run(
    reference_file: str,
    target: str
) -> str
```

**Parameters**:
- `reference_file`: Reference voice sample path
- `target`: Target file or directory path

**Returns**: Report file path (str)

**Example**:
```python
pipeline = VoiceSearchPipeline()
report_path = pipeline.run("speaker.wav", "videos/")
```

### 9.2 DominantSpeakerExtractor

Dominant speaker extraction class.

#### Initialization

```python
DominantSpeakerExtractor(
    device: str = None,
    min_segment_duration: float = 0.5,
    sample_rate: int = 16000,
    auth_token: str = None
)
```

**Parameters**:
- `device`: Device to use ('cuda' or 'cpu'), None for auto detection
- `min_segment_duration`: Minimum segment duration (seconds)
- `sample_rate`: Output audio sample rate
- `auth_token`: HuggingFace authentication token

#### extract_dominant_speaker()

Automatically extract dominant speaker.

```python
extract_dominant_speaker(
    audio_path: str,
    output_path: str,
    num_speakers: int = None,
    save_statistics: bool = True
) -> Tuple[str, Dict]
```

**Parameters**:
- `audio_path`: Input audio path
- `output_path`: Output audio path
- `num_speakers`: Number of speakers, None for auto detection
- `save_statistics`: Whether to save statistics

**Returns**: (output path, statistics dictionary)

**Example**:
```python
extractor = DominantSpeakerExtractor()
output_path, stats = extractor.extract_dominant_speaker(
    "interview.wav",
    "main_speaker.wav"
)
```

#### perform_diarization()

Perform speaker diarization.

```python
perform_diarization(
    audio_path: str,
    num_speakers: int = None
) -> List[SpeakerSegment]
```

**Parameters**:
- `audio_path`: Audio file path
- `num_speakers`: Number of speakers

**Returns**: List of speaker segments

#### get_speaker_statistics()

Get speaker statistics.

```python
get_speaker_statistics(
    segments: List[SpeakerSegment]
) -> Dict[str, SpeakerStatistics]
```

**Parameters**:
- `segments`: List of speaker segments

**Returns**: Speaker statistics dictionary

### 9.3 VoiceEmbedder

Voiceprint feature extraction class.

#### Initialization

```python
VoiceEmbedder(device: str = None)
```

**Parameters**:
- `device`: Device to use ('cuda' or 'cpu')

#### extract_embedding()

Extract voiceprint of single audio file.

```python
extract_embedding(audio_path: str) -> np.ndarray
```

**Parameters**:
- `audio_path`: Audio file path

**Returns**: 512-dimensional voiceprint vector

**Example**:
```python
embedder = VoiceEmbedder()
embedding = embedder.extract_embedding("speaker.wav")
print(embedding.shape)  # (512,)
```

#### extract_embeddings_batch()

Batch extract voiceprints of multiple audio files.

```python
extract_embeddings_batch(
    audio_paths: List[str],
    skip_errors: bool = True
) -> List[np.ndarray]
```

**Parameters**:
- `audio_paths`: List of audio file paths
- `skip_errors`: Whether to skip errors

**Returns**: List of voiceprint vectors

#### cosine_similarity()

Calculate similarity of two voiceprints (static method).

```python
@staticmethod
cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float
```

**Parameters**:
- `emb1`: First voiceprint vector
- `emb2`: Second voiceprint vector

**Returns**: Similarity score (0-1)

**Example**:
```python
similarity = VoiceEmbedder.cosine_similarity(emb1, emb2)
print(f"Similarity: {similarity:.4f}")
```

### 9.4 VoiceMatcher

Voice matching class.

#### Initialization

```python
VoiceMatcher(
    similarity_threshold: float = 0.75,
    window_size: float = 3.0,
    hop_size: float = 0.5,
    min_segment_duration: float = 1.0,
    merge_threshold: float = 1.0
)
```

**Parameters**:
- `similarity_threshold`: Similarity threshold
- `window_size`: Window size (seconds)
- `hop_size`: Step size (seconds)
- `min_segment_duration`: Minimum segment duration
- `merge_threshold`: Merge threshold

#### match()

Execute matching.

```python
match(
    reference_embedding: np.ndarray,
    target_embeddings: List[np.ndarray],
    embeddings_per_second: float = 1.0
) -> List[MatchSegment]
```

**Parameters**:
- `reference_embedding`: Reference voiceprint
- `target_embeddings`: Target voiceprint sequence
- `embeddings_per_second`: Number of embeddings per second

**Returns**: List of matched segments

### 9.5 SegmentExtractor

Audio segment extraction class.

#### extract_segment()

Extract single segment.

```python
extract_segment(
    audio_path: str,
    start_time: float,
    end_time: float,
    output_path: str
) -> str
```

**Parameters**:
- `audio_path`: Audio file path
- `start_time`: Start time (seconds)
- `end_time`: End time (seconds)
- `output_path`: Output path

**Returns**: Output path

#### extract_multiple_segments()

Extract multiple segments.

```python
extract_multiple_segments(
    audio_path: str,
    segments: List[TimeSegment],
    output_dir: str,
    naming_template: str = "{index}.wav"
) -> List[str]
```

**Parameters**:
- `audio_path`: Audio file path
- `segments`: List of segments
- `output_dir`: Output directory
- `naming_template`: Naming template

**Returns**: List of output paths

---

## 10. Performance and Optimization

### 10.1 Performance Metrics

#### Processing Speed

| Processing Stage | CPU | GPU (CUDA) |
|---------|-----|------------|
| Speaker extraction (10-min audio) | ~10 minutes | ~1-2 minutes |
| Voiceprint extraction (10-min audio) | ~2 minutes | ~20 seconds |
| Similarity matching (10-min audio) | ~1 minute | ~10 seconds |
| Total processing time (10-min audio) | ~13 minutes | ~2 minutes |

#### Accuracy

| Audio Quality | Speaker Diarization | Voiceprint Matching |
|---------|-----------|---------|
| High quality (clear, low noise) | 95%+ | 95%+ |
| Medium quality (normal noise) | 85-90% | 85-90% |
| Low quality (high noise, overlapping) | 70-80% | 70-80% |

#### Resource Usage

| Mode | Memory | GPU Memory |
|-----|-------|-----------|
| CPU Mode | 2-4 GB | - |
| GPU Mode | 2-4 GB | 4-8 GB VRAM |

### 10.2 Performance Optimization Recommendations

#### Use GPU Acceleration

```python
# Auto detect and use GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

# Batch processing improves GPU utilization
embeddings = model(batch_audio)  # batch_size = 32
```

**Performance Improvement**:
- Voiceprint extraction: 50-100x speedup
- Speaker diarization: 5-10x speedup

#### Batch Processing

```python
# Batch extract embeddings
embeddings = embedder.extract_embeddings_batch(audio_files)

# Batch similarity calculation
similarities = np.dot(embeddings, reference_embedding)
```

#### Vectorized Computation

```python
# Use NumPy vectorized operations
similarities = np.dot(embeddings, reference)  # Fast

# Avoid Python loops
# for emb in embeddings:
#     sim = np.dot(emb, reference)  # Slow
```

#### Memory Optimization

```python
# Use generators to process large files
def process_large_file(audio_path):
    for chunk in audio_chunks(audio_path):
        embedding = extract_embedding(chunk)
        yield embedding

# Release memory in time
del large_tensor
torch.cuda.empty_cache()
```

#### Caching Strategy

```python
# Cache reference embedding
reference_embedding = extract_embedding(reference_file)

# Reuse, avoid repeated extraction
for target in targets:
    match(reference_embedding, target)
```

### 10.3 Best Practices

#### Prepare Reference Audio

**Recommended Approach:**
- Use clear recordings with minimal background noise
- Reference audio length > 30 seconds (longer is better)
- If it contains multi-person conversation, use `--auto-extract-speaker`
- Ensure target speaker speaks the most in reference audio

**Avoid:**
- Too short audio (< 10 seconds)
- Extremely poor quality or excessive noise
- Target speaker speaks very little

#### Adjust Parameters

**High Precision Scenarios** (e.g., legal, media):
```bash
--threshold 0.85 --window 2.0 --hop 0.25
```

**High Recall Scenarios** (e.g., initial screening):
```bash
--threshold 0.65 --window 4.0 --hop 1.0
```

**Balanced Mode** (default):
```bash
--threshold 0.75 --window 3.0 --hop 0.5
```

#### Batch Processing Optimization

```python
# Reuse embedder and extractor
pipeline = VoiceSearchPipeline()

for video in video_list:
    try:
        pipeline.process_single_file(ref_embedding, video)
    except Exception as e:
        print(f"Skip {video}: {e}")
        continue
```

---

## Appendix

### A. Similarity Score Interpretation

| Score Range | Meaning | Recommended Action |
|---------|------|---------|
| > 0.85 | Very high confidence | Almost certainly same person |
| 0.75-0.85 | High confidence | Very likely same person (default threshold) |
| 0.65-0.75 | Medium confidence | Possibly same person, needs manual verification |
| 0.50-0.65 | Low confidence | Unlikely same person |
| < 0.50 | Very low confidence | Almost certainly different people |

### B. Project Structure

```
VoiceSearch/
├── main.py                              # Main entry point
├── dominant_speaker_extractor.py       # Speaker extraction module
├── audio_extractor.py                   # Audio extraction module
├── voice_embedder.py                    # Voiceprint feature extraction module
├── voice_matcher.py                     # Voice matching engine
├── segment_extractor.py                 # Segment extraction module
├── requirements.txt                     # Python dependencies
│
├── README.md                            # Quick start guide
├── TECHNICAL_GUIDE.md                   # This file (complete technical documentation)
│
├── example_dominant_speaker.py          # Speaker extraction example
├── example_usage.py                     # Voiceprint extraction example
├── audio_processing_example.py          # Audio processing example
│
└── output/                              # Output directory
    ├── clean_reference/                 # Clean reference audio
    ├── matched_segments/                # Matched segments
    ├── reports/                         # JSON reports
    └── voice_search.log                 # Execution log
```

### C. Dependencies

#### Core Dependencies

```
torch>=2.0.0                 # Deep learning framework
torchaudio>=2.0.0            # Audio processing
pyannote.audio>=3.1.0        # Speaker diarization and voiceprint extraction
```

#### Audio Processing

```
ffmpeg-python>=0.2.0         # FFmpeg Python interface
pydub>=0.25.0                # Audio segment processing
librosa>=0.9.0               # Audio analysis
soundfile>=0.11.0            # Audio file I/O
```

#### Other Tools

```
numpy>=1.21.0                # Numerical computing
tqdm>=4.62.0                 # Progress bar
```

### D. Licenses and Disclaimers

#### Open Source Projects Used

- **pyannote.audio**: MIT License - https://github.com/pyannote/pyannote-audio
- **FFmpeg**: LGPL/GPL - https://ffmpeg.org/
- **PyTorch**: BSD License - https://pytorch.org/

#### Model Licenses

Using pyannote.audio pre-trained models requires:
1. Accept HuggingFace model license
2. Register HuggingFace account
3. For research and non-commercial use only

### E. Contact and Support

**Issue Reports**: GitHub Issues

**Feature Requests**: Pull Requests

**Technical Support**: See this technical documentation

---

**Enjoy using Voice Search!**

If you have any questions, please refer to the relevant sections of this documentation or check the log file `voice_search.log`.
