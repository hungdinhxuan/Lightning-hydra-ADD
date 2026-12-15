from .base import BaseAugmentor
from .utils import recursive_list_files, librosa_to_pydub
import scipy.signal as ss
import librosa
import random
import numpy as np

import logging
logger = logging.getLogger(__name__)
class ReverbAugmentor(BaseAugmentor):
    def __init__(self, config: dict):
        """
        Reverb augmentation
        Config:
        rir_path: str, path to the folder containing RIR files
        (RIR dataset example https://www.openslr.org/28/)
        min_wet, max_wet: float in [0, 1], optional. The wet share is drawn
        uniformly from this range per sample. Both default to 1.0, which is a
        fully wet convolution -- the behaviour every earlier run was trained
        and scored with.
        """
        super().__init__(config)
        self.rir_path = config["rir_path"]
        self.rir_file = self.select_rir(self.rir_path)
        # Measured on hifi_harp_train_80: direct-to-reverberant ratio has a
        # median of -0.5 dB and a 25th percentile of -2.2 dB, i.e. the corpus is
        # entirely far-field, a microphone metres from the talker. Phone-in-hand
        # capture sits at +5 to +20 dB. Mixing part of the dry signal back in
        # raises the effective DRR, so one far-field corpus covers a range of
        # distances instead of only its own.
        self.min_wet = float(config.get("min_wet", 1.0))
        self.max_wet = float(config.get("max_wet", 1.0))
        if not 0.0 <= self.min_wet <= self.max_wet <= 1.0:
            raise ValueError(
                f"min_wet and max_wet must satisfy 0 <= min <= max <= 1; "
                f"got min_wet={self.min_wet}, max_wet={self.max_wet}"
            )

    @staticmethod
    def mix_dry_wet(dry: np.ndarray, rir: np.ndarray, wet_share: float) -> np.ndarray:
        """Blend the dry signal with its reverberated copy.

        The wet copy is aligned to the dry signal on the RIR's direct-path peak
        first. On this corpus that peak sits 3 to 62 ms into the file, and
        adding an unaligned copy on top of the dry signal is comb filtering, not
        reverberation. Aligning also trims the convolution tail back to the
        input length.

        Levels are matched before mixing so `wet_share` controls the
        direct-to-reverberant ratio rather than the loudness: a far-field RIR
        spreads the same energy over a longer window and comes out quieter.
        """
        wet = ss.fftconvolve(dry, rir)
        onset = int(np.argmax(np.abs(rir)))
        wet = wet[onset:onset + len(dry)]
        if len(wet) < len(dry):
            wet = np.pad(wet, (0, len(dry) - len(wet)))

        dry_rms = np.sqrt(np.mean(np.square(dry)))
        wet_rms = np.sqrt(np.mean(np.square(wet)))
        if wet_rms > 0 and dry_rms > 0:
            wet = wet * (dry_rms / wet_rms)

        return (1.0 - wet_share) * dry + wet_share * wet

    def select_rir(self, rir_path):
        """
        Randomly select the RIR file from the `rir_path`
        
        :param rir_path: path to the folder containing RIR files
        
        :return: path to the selected RIR file
        """
        rir_list = recursive_list_files(rir_path)
        if not rir_list:
            raise FileNotFoundError(
                f"no RIR audio files found under {rir_path}; "
                "random.choice would otherwise fail with a bare IndexError"
            )
        return random.choice(rir_list)

    def transform(self):
        """
        Reverb the audio by convolving with the RIR file selected from `rir_path`
        """
        # mono=False: ambisonic RIR sets (HiFi-HARP FOA/7OA) are 4- or 64-channel.
        # librosa's default mono=True averages them, but only channel 0 (W, the
        # omni component) is a pressure impulse response -- the X/Y/Z dipoles are
        # signed, so averaging them into W does not yield a usable RIR.
        rir_data, _ = librosa.load(self.rir_file, sr=self.sr, mono=False)
        if rir_data.ndim > 1:
            rir_data = rir_data[0]
        if self.min_wet >= 1.0:
            # fftconvolve, not np.convolve: direct convolution of a 64000-sample clip
            # with a 1 s RIR takes ~6.8 s, which stalls the dataloader. Same result to
            # within 4e-13.
            reverberate = ss.fftconvolve(self.data, rir_data)
        else:
            wet_share = random.uniform(self.min_wet, self.max_wet)
            reverberate = self.mix_dry_wet(self.data, rir_data, wet_share)
        # Rescale to the input's peak. librosa_to_pydub casts to int16 without
        # clipping, so any sample above 1.0 wraps around into loud noise.
        peak = np.max(np.abs(reverberate))
        if peak > 0:
            reverberate = reverberate * (np.max(np.abs(self.data)) / peak)

        # transform to pydub audio segment
        self.augmented_audio = librosa_to_pydub(reverberate, sr=self.sr)
    
        