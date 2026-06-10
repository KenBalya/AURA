from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from aura.core.contracts import AudioArtifact


class FFmpegAudioExtractor:
    def __init__(self, *, sample_rate: int = 16000, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels

    def extract(self, video_path: str) -> AudioArtifact:
        video_path = str(video_path)

        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_wav_path = temp.name
        temp.close()

        cmd = [
            "ffmpeg",
            "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(self.sample_rate),
            "-ac", str(self.channels),
            temp_wav_path,
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if result.returncode != 0:
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)

            raise RuntimeError(
                "ffmpeg failed while extracting audio:\n"
                + result.stderr[-3000:]
            )

        return AudioArtifact(path=temp_wav_path, temporary=True)


def extract_audio_to_temp_wav(video_path: str, *, sample_rate: int = 16000, channels: int = 1) -> str:
    return FFmpegAudioExtractor(sample_rate=sample_rate, channels=channels).extract(video_path).path
