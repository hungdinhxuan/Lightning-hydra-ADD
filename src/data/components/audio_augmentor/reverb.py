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
        """
        super().__init__(config)
        self.rir_path = config["rir_path"]
        self.rir_file = self.select_rir(self.rir_path)
        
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
        # fftconvolve, not np.convolve: direct convolution of a 64000-sample clip
        # with a 1 s RIR takes ~6.8 s, which stalls the dataloader. Same result to
        # within 4e-13.
        reverberate = ss.fftconvolve(self.data, rir_data)
        # Rescale to the input's peak. librosa_to_pydub casts to int16 without
        # clipping, so any sample above 1.0 wraps around into loud noise.
        peak = np.max(np.abs(reverberate))
        if peak > 0:
            reverberate = reverberate * (np.max(np.abs(self.data)) / peak)

        # transform to pydub audio segment
        self.augmented_audio = librosa_to_pydub(reverberate, sr=self.sr)
    
        