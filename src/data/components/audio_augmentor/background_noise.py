from .base import BaseAugmentor
from .utils import recursive_list_files
from pydub import AudioSegment
import random
import numpy as np
from .utils import librosa_to_pydub

import logging
logger = logging.getLogger(__name__)


class BackgroundNoiseAugmentor(BaseAugmentor):
    def __init__(self, config: dict):
        """
        Background noise augmentation method.

        Config:
        noise_path: str, path to the folder containing noise files
        min_SNR_dB: int, min SNR in dB
        max_SNR_dB: int, max SNR in dB
        """
        super().__init__(config)
        self.noise_path = config["noise_path"]
        self.noise_list = self.select_noise(self.noise_path)
        self.min_SNR_dB = config["min_SNR_dB"]
        self.max_SNR_dB = config["max_SNR_dB"]

    def select_noise(self, noise_path: str) -> list:
        noise_list = recursive_list_files(noise_path)
        if not noise_list:
            raise FileNotFoundError(
                f"no noise audio files found under {noise_path}; "
                "random.choice would otherwise fail with a bare IndexError"
            )
        return noise_list

    def load(self, input_path: str):
        """
        :param input_path: path to the input audio file
        """
        # load with librosa
        super().load(input_path)

        # Convert to pydub audio segment
        self.audio_data = librosa_to_pydub(self.data, sr=self.sr)

    def transform(self):
        # Load audio files
        noise_file = AudioSegment.from_file(random.choice(self.noise_list))

        # Set the desired SNR (signal-to-noise ratio) level in decibels
        SNR_dB = random.randint(self.min_SNR_dB, self.max_SNR_dB)

        # overlay() truncates the noise to the speech length, so the level has to
        # be measured on the slice that actually gets mixed in. Measuring the
        # whole file biased the achieved SNR by +2-3 dB, since MUSAN noise and
        # music files run far longer than one training clip.
        noise_file = noise_file[: len(self.audio_data)]

        # Levels in dBFS (negative). SNR in dB is their difference, so the gain
        # that puts the noise at the requested SNR below the speech is
        # signal - noise - SNR. The previous form (SNR * noise / signal) divided
        # two dBFS values, which is dimensionally meaningless, and applied the
        # result to the speech instead of the noise -- a requested 10 dB SNR on
        # -20 dBFS speech and -30 dBFS noise came out at about 25 dB.
        signal_dBFS = self.audio_data.dBFS
        noise_dBFS = noise_file.dBFS

        if not np.isfinite(signal_dBFS) or not np.isfinite(noise_dBFS):
            # digital silence on either side -> dBFS is -inf and the gain is
            # undefined; leave the audio untouched rather than emit NaNs.
            logger.warning(f"skipping background noise: silent segment in {self.noise_path}")
            self.augmented_audio = self.audio_data
            return

        noise_gain_dB = signal_dBFS - noise_dBFS - SNR_dB

        # Gain the noise, not the speech, so clip levels stay comparable across
        # augmented and unaugmented samples.
        self.augmented_audio = self.audio_data.overlay(noise_file.apply_gain(noise_gain_dB))
