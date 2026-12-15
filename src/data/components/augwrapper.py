import itertools
import os
import subprocess
import numpy as np
import librosa
import scipy.signal

# Per-process counter behind the private temp names the codec round-trip uses.
# A dataloader worker is a separate process, so pid plus this is unique per
# attempt without any locking.
_CODEC_SEQ = itertools.count()

from src.data.components.RawBoost import ISD_additive_noise, LnL_convolutive_noise, SSI_additive_noise, normWav
from src.data.components.audio_augmentor import BackgroundNoiseAugmentor, PitchAugmentor, ReverbAugmentor, SpeedAugmentor, VolumeAugmentor, TelephoneEncodingAugmentor, GaussianAugmentor, CopyPasteAugmentor, BaseAugmentor, TimeMaskingAugmentor, FrequencyMaskingAugmentor, MaskingAugmentor, TimeSwapAugmentor, FrequencySwapAugmentor, SwappingAugmentor, LinearFilterAugmentor, BandpassAugmentor, TimeStretchAugmentor, HighPassFilterAugmentor, LowPassFilterAugmentor, AutoTuneAugmentor, EchoAugmentor, AmplitudeModulationAugmentor, GaussianAugmentorV1, BackgroundMusicAugmentorDeepen, BackgroundNoiseAugmentorDeepen, BackgroundMusicAugmentorDeepen, FrequencyOperationAugmentorDeepen, ResampleAugmentor, BackgroundNoiseAugmentorAudiomentations, EchoAugmentorDeepen
from src.data.components.audio_augmentor.utils import pydub_to_librosa, librosa_to_pydub, recursive_list_files
from src.data.components import telephony_codec as telephony

import soundfile as sf
import random

SUPPORTED_AUGMENTATION = [
    'background_noise_5_15', 'pitch_1', 'volume_10', 'reverb_1', 'speed_01', 'telephone_g722', 'gaussian_1', 'gaussian_2', 'gaussian_2_5', 'gaussian_3',
    'RawBoostdf', 'RawBoost12', 'RawBoostFull', 'copy_paste_80', 'copy_paste_r', 'time_masking', 'masking', 'time_swap', 'time_stretch_v1', 'pitch_v1', 'background_noise_v1', 'highpass_filter_v1',
    'freq_swap', 'swapping', 'frequency_masking', 'linear_filter', 'mp32flac', 'ogg2flac', 'nonspeechtrim',
    'bandpass_0_4000', 'griffinlim_downsample', 'lowpass_hifigan_asvspoof5', 'lowpass_hifigan', 'librosa_downsample', 'none',
    'autotune_v1', 'amplitude_modulation_v1', 'echo_v1', 'gaussian_v1', 'autotune_deepen', 'background_music_deepen', 'background_noise_deepen', 'background_music_deepen', 'freq_operation_deepen', 'lowpass_filter_v1', 'resample_v1', 'background_noise_audiomentations',
    'background_noise_0_25', 'reverb_drywet', 'telephony_codec', 'adv_filter', 'adv_filter_telephony', 'asv5_codec', 'adv_filter_asv5_codec',
    'background_noise_0_25_shard', 'reverb_drywet_shard']


def audio_transform(filepath: str, aug_type: BaseAugmentor, config: dict, online: bool = False, lrs=False):
    """
    filepath: str, input audio file path
    aug_type: BaseAugmentor, augmentation type object
    config: dict, configuration dictionary
    online: bool, if True, return the augmented audio waveform, else save the augmented audio file
    """
    at = aug_type(config)
    at.load(filepath)
    at.transform()
    if online:
        audio = at.augmented_audio
        if lrs:
            return audio
        return pydub_to_librosa(audio)
    else:
        at.save()

def echo_deepen(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'echo_deepen', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'echo_deepen')
    args.out_format = 'wav'

    config = {
        "aug_type": "echo_deepen",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_delay": 100,
        "max_delay": 1000,
        "min_decay": 0.3,
        "max_decay": 0.9
    }

    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=EchoAugmentorDeepen, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=EchoAugmentorDeepen, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
def background_noise_audiomentations(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'background_noise_audiomentations', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'background_noise_audiomentations')
    args.out_format = 'wav'

    config = {
        "aug_type": "background_noise_audiomentations",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_snr_db": 3,
        "max_snr_db": 30
    }
    
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=BackgroundNoiseAugmentorAudiomentations, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=BackgroundNoiseAugmentorAudiomentations, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def background_noise_5_15(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'background_noise', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'background_noise')
    args.out_format = 'wav'
    config = {
        "aug_type": "background_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_SNR_dB": 5,
        "max_SNR_dB": 15
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=BackgroundNoiseAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=BackgroundNoiseAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def background_noise_0_25(x, args, sr=16000, audio_path=None):
    """Background noise over the SNR range real recordings actually span.

    `background_noise_5_15` draws 5-15 dB, which is the moderately-to-heavily
    noisy end only: the model never sees the mild noise that most in-the-wild
    audio carries, and never sees the severe end either. It also always mixes in
    the opening seconds of the noise file. This variant widens the range and
    walks the whole noise corpus.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'background_noise_0_25', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'background_noise_0_25')
    args.out_format = 'wav'
    config = {
        "aug_type": "background_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_SNR_dB": 0,
        "max_SNR_dB": 25,
        "random_offset": True,
    }
    if (args.online_aug):
        return audio_transform(
            filepath=audio_path, aug_type=BackgroundNoiseAugmentor, config=config, online=True)
    if os.path.exists(aug_audio_path):
        waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    audio_transform(
        filepath=audio_path, aug_type=BackgroundNoiseAugmentor, config=config, online=False)
    waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
    return waveform


def autotune_v1(x, args, sr=16000, audio_path=None):
    '''
        This function doesn't work with online augmentation
    '''
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'autotune', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'autotune')
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    args.out_format = 'wav'
    config = {
        "aug_type": "autotune",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path
    }

    if os.path.exists(aug_audio_path):
        waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        # audio_transform(
        #     filepath=audio_path, aug_type=AutoTuneAugmentor, config=config, online=False)
        # waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        # return waveform
        raise ValueError("This function doesn't work with online augmentation")

def autotune_deepen(x, args, sr=16000, audio_path=None):
    '''
        This function doesn't work with online augmentation
    '''
    aug_dir = args.aug_dir
    
    # Make sure that audio_path is .wav file
    audio_path = audio_path.split('.')[0] + '.wav'
        
    aug_audio_path = os.path.join(aug_dir, 'auto_tune_output', audio_path)
    args.output_path = aug_audio_path
    
    args.out_format = 'wav'
    config = {
        "aug_type": "autotune",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path
    }

    if os.path.exists(aug_audio_path):
        waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        raise ValueError("This function doesn't work with online augmentation")

def freq_operation_deepen(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'freq_operation_deepen', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'freq_operation_deepen')
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    args.out_format = 'wav'
    
    config = {
        "aug_type": "freq_operation_deepen",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "num_operations": 1,
        "max_freq": 4300,
        "min_energy": 0.01,
        "max_energy": 0.1
    }
    
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=FrequencyOperationAugmentorDeepen, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=FrequencyOperationAugmentorDeepen, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def echo_v1(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'echo', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'echo')
    
    
    args.out_format = 'wav'
    config = {
        "aug_type": "echo",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_delay": 0.1,
        "max_delay": 1.0,
        "min_decay": 0.3,
        "max_decay": 0.9
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=EchoAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=EchoAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def resample_v1(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'resample', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'resample')
    
    args.out_format = 'wav'
    config = {
        "aug_type": "resample",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_sample_rate": 16000,
        "max_sample_rate": 24000
    }
    
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=ResampleAugmentor, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=ResampleAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def amplitude_modulation_v1(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'amplitude_modulation', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'amplitude_modulation')
    
    args.out_format = 'wav'
    config = {
        "aug_type": "amplitude_modulation",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_frequency": 0.5,
        "max_frequency": 5.0
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=AmplitudeModulationAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=AmplitudeModulationAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def highpass_filter_v1(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'highpass_filter', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'highpass_filter')
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    args.out_format = 'wav'
    config = {
        "aug_type": "highpass_filter",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_cutoff_freq": 2000,
        "max_cutoff_freq": 4000
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=HighPassFilterAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=HighPassFilterAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def lowpass_filter_v1(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'lowpass_filter', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'lowpass_filter')
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    args.out_format = 'wav'
    config = {
        "aug_type": "lowpass_filter",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_cutoff_freq": 2000,
        "max_cutoff_freq": 4000
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=LowPassFilterAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=LowPassFilterAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def background_noise_v1(x, args, sr=16000, audio_path=None):
    # if args.aug_dir is None:
    #     print(args)
    #     raise ValueError(
    #         "Error: args.aug_dir is None. Please set the augmentation directory.")
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'background_noise', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'background_noise')
    args.out_format = 'wav'
    config = {
        "aug_type": "background_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
        "min_SNR_dB": -6,
        "max_SNR_dB": 15
    }

    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=BackgroundNoiseAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=BackgroundNoiseAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def background_noise_deepen(x, args, sr=16000, audio_path=None):
    
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'background_noise', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'background_noise')
    args.out_format = 'wav'
    config = {
        "aug_type": "background_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "noise_path": args.noise_path,
    }

    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=BackgroundNoiseAugmentorDeepen, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=BackgroundNoiseAugmentorDeepen, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def background_music_deepen(x, args, sr=16000, audio_path=None):
    
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    args.input_path = os.path.dirname(audio_path)
    aug_audio_path = os.path.join(aug_dir, 'background_music', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'background_music')
    args.out_format = 'wav'
    config = {
        "aug_type": "background_music",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "music_path": args.music_path,
    }

    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=BackgroundMusicAugmentorDeepen, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=BackgroundMusicAugmentorDeepen, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def none(x, args, sr=16000, audio_path=None):
    """
    No augmentation
    """
    waveform, _ = librosa.load(audio_path, sr=sr, mono=True)
    return waveform


def pitch_1(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with pitch shift of -1 to 1
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'pitch', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'pitch')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "pitch",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_semitones": -1,
        "max_semitones": 1
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=PitchAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(filepath=audio_path,
                            aug_type=PitchAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def pitch_v1(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with pitch shift of -5 to 5
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'pitch', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'pitch')
    
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "pitch",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_semitones": -5,
        "max_semitones": 5
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=PitchAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(filepath=audio_path,
                            aug_type=PitchAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def volume_10(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with volume change of -10 to 10 dBFS
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'volume', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'volume')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "volume",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_volume_dBFS": -10,
        "max_volume_dBFS": 10
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=VolumeAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=VolumeAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def reverb_1(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with reverb effect
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'reverb', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'reverb')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "reverb",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "rir_path": args.rir_path,
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=ReverbAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=ReverbAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def reverb_drywet(x, args, sr=16000, audio_path=None):
    """Reverb across a range of talker distances, not just far-field.

    `reverb_1` convolves fully wet, so every sample inherits the RIR corpus's
    own direct-to-reverberant ratio -- median -0.5 dB on hifi_harp, a
    microphone metres away. Blending 20-100% wet spans that far-field end
    through to near-field capture, which is what a phone in the hand produces
    and what most in-the-wild audio actually is.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'reverb_drywet', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'reverb_drywet')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "reverb",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "rir_path": args.rir_path,
        "min_wet": 0.2,
        "max_wet": 1.0,
    }
    if (args.online_aug):
        return audio_transform(
            filepath=audio_path, aug_type=ReverbAugmentor, config=config, online=True)
    if os.path.exists(aug_audio_path):
        waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    audio_transform(
        filepath=audio_path, aug_type=ReverbAugmentor, config=config, online=False)
    waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
    return waveform


# ---- in-memory channel augmentation for shard pipelines ---------------------------------
# `background_noise_0_25` and `reverb_drywet` reload the utterance from its file path, and on
# every call re-walk the noise / RIR directory and decode a whole noise file (MUSAN music runs
# for minutes). Shard pipelines have no source file and need hundreds of samples/s, so these
# variants take the decoded waveform, list each corpus once per worker process and read only
# the excerpt they mix in. The distributions are the same: integer SNR uniform in [0, 25] dB
# from a random offset into the (tiled) noise file, and a 20-100 % wet share with the RIR
# aligned on its direct path, rescaled to the input peak.
_CORPUS_FILES: dict = {}
_SOUND_INFO: dict = {}


def _corpus_files(path):
    files = _CORPUS_FILES.get(path)
    if files is None:
        files = recursive_list_files(path)
        if not files:
            raise FileNotFoundError(f"no audio files found under {path}")
        _CORPUS_FILES[path] = files
    return files


def _read_mono(path, sr, start=0, frames=-1, first_channel=False):
    data, file_sr = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    # ambisonic / multi-mic RIRs: only channel 0 is a pressure response (see ReverbAugmentor)
    data = data[:, 0] if first_channel else data.mean(axis=1)
    if file_sr != sr:
        data = librosa.resample(data, orig_sr=file_sr, target_sr=sr, res_type="soxr_hq")
    return data


def _noise_excerpt(path, n, sr):
    info = _SOUND_INFO.get(path)
    if info is None:
        info = _SOUND_INFO[path] = sf.info(path)
    if info.samplerate == sr and info.frames >= n:
        start = random.randint(0, info.frames - n)
        return _read_mono(path, sr, start=start, frames=n)
    noise = _read_mono(path, sr)
    if len(noise) == 0:
        return noise
    if len(noise) < n:  # short files are tiled, as BackgroundNoiseAugmentor does with random_offset
        noise = np.tile(noise, -(-n // len(noise)))
    start = random.randint(0, len(noise) - n)
    return noise[start:start + n]


def background_noise_0_25_shard(x, args, sr=16000, audio_path=None):
    """`background_noise_0_25` on the decoded waveform (noise corpus: args.noise_path)."""
    x = np.asarray(x, dtype=np.float32)
    noise = _noise_excerpt(random.choice(_corpus_files(args.noise_path)), len(x), sr)
    snr_db = random.randint(0, 25)
    signal_rms = np.sqrt(np.mean(np.square(x)))
    noise_rms = np.sqrt(np.mean(np.square(noise))) if len(noise) else 0.0
    if not (signal_rms > 0 and noise_rms > 0 and np.isfinite(signal_rms) and np.isfinite(noise_rms)):
        return x  # digital silence on either side: gain undefined, leave the audio untouched
    mixed = x + noise * (signal_rms / noise_rms / 10 ** (snr_db / 20))
    return np.clip(mixed, -1.0, 1.0)  # pydub's overlay saturates at full scale too


def reverb_drywet_shard(x, args, sr=16000, audio_path=None):
    """`reverb_drywet` on the decoded waveform (RIR corpus: args.rir_path)."""
    x = np.asarray(x, dtype=np.float32)
    rir = _read_mono(random.choice(_corpus_files(args.rir_path)), sr, first_channel=True)
    if len(rir) == 0 or not np.any(rir):
        return x
    y = ReverbAugmentor.mix_dry_wet(x, rir, random.uniform(0.2, 1.0))
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y * (np.max(np.abs(x)) / peak)
    return y.astype(np.float32)


def speed_01(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with speed change of 0.9 to 1.1
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'speed', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'speed')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "speed",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_speed_factor": 0.9,
        "max_speed_factor": 1.1
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=SpeedAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(filepath=audio_path,
                            aug_type=SpeedAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def telephone_g722(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with telephone encoding g722 and bandpass filter
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'telephone', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'telephone')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "telephone",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "encoding": "g722",
        "bandpass": {
            "lowpass": "3400",
            "highpass": "400"
        }
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=TelephoneEncodingAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=TelephoneEncodingAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def telephony_codec(x, args, sr=16000, audio_path=None):
    """Random telephony channel: NB/WB band limit, real codec round trip (G.711/G.722/G.726/G.723.1/GSM-FR/
    AMR-NB/AMR-WB/Opus/Speex), then packet loss + jitter + PLC on half of the calls. Online only."""
    rng = np.random.default_rng()
    codec = str(rng.choice(list(telephony.CODECS)))
    bitrate = int(rng.choice(telephony.CODECS[codec]["bitrates"]))
    y, _ = telephony.telephony_augment(np.asarray(x, dtype=np.float32), sr, codec, bitrate,
                                       telephony.draw_network(rng), rng)
    return y


_ADV_BANK = {}
ADV_MAX_SPOOF_ACC = 50.0  # keep filters that pushed most held-out spoof past the threshold
ADV_MIN_BONA_ACC = 95.0   # ... without breaking bona fide


def load_adv_bank(path):
    """Filters from scripts/adv_filter_bank.py that work: a list of (orders, taps) arrays. Cached per process."""
    if path not in _ADV_BANK:
        import torch
        bank = torch.load(path, map_location="cpu", weights_only=False)
        keep = [f["h"].numpy() for f in bank
                if f["spoof_acc_adv"] <= ADV_MAX_SPOOF_ACC and f["bona_acc_adv"] >= ADV_MIN_BONA_ACC]
        if not keep:
            raise ValueError(f"no usable filter in {path}")
        _ADV_BANK[path] = keep
    return _ADV_BANK[path]


def apply_adv_filter(x, h):
    """y = sum_k h_k * x^(k+1), same length and RMS as x (the AdvFilter forward of adv_filter_bank.py)."""
    x = np.asarray(x, dtype=np.float32)
    y = sum(scipy.signal.fftconvolve(x ** (k + 1), h[k], mode="same") for k in range(h.shape[0]))
    y = y * np.sqrt(np.mean(x ** 2) / (np.mean(y ** 2) + 1e-8))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def adv_filter(x, args, sr=16000, audio_path=None):
    """One random white-box adversarial filter (Malafide/Malacopula style) from the bank at
    args.adv_filter_bank or $ADV_FILTER_BANK. Drawn per sample regardless of label, like every
    method here, so a filter cannot become a class cue."""
    path = getattr(args, "adv_filter_bank", None) or os.environ.get("ADV_FILTER_BANK")
    if not path:
        raise ValueError("adv_filter needs args.adv_filter_bank or ADV_FILTER_BANK")
    bank = load_adv_bank(path)
    return apply_adv_filter(x, bank[np.random.randint(len(bank))])


def adv_filter_telephony(x, args, sr=16000, audio_path=None):
    """adv_filter, then telephony_codec: ASVspoof5's AT attacks are hardest under codecs."""
    return telephony_codec(adv_filter(x, args, sr, audio_path), args, sr, audio_path)


def asv5_codec(x, args, sr=16000, audio_path=None):
    """Plain codec round trip (no band-pass, no network) over ASVspoof5's eval codecs and bitrate
    ranges, neural codecs excluded (telephony_codec.ASV5_CODECS)."""
    rng = np.random.default_rng()
    codec = str(rng.choice(list(telephony.ASV5_CODECS)))
    bitrate = int(rng.choice(telephony.ASV5_CODECS[codec]["bitrates"]))
    return telephony.codec_roundtrip(np.asarray(x, dtype=np.float32), sr, codec, bitrate,
                                     table=telephony.ASV5_CODECS).astype(np.float32)


def adv_filter_asv5_codec(x, args, sr=16000, audio_path=None):
    """adv_filter, then asv5_codec: ASVspoof5's AT attacks are hardest under its codecs."""
    return asv5_codec(adv_filter(x, args, sr, audio_path), args, sr, audio_path)


def bandpass_0_4000(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with bandpass filter of 0 to 4000 Hz
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'bandpass', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'bandpass')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "bandpass",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "lowpass": "4000",
        "highpass": "0"
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=BandpassAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=BandpassAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def time_stretch_v1(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with time stretch by factor between 0.8 (slower) and 1.2 (faster)
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'time_stretch', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'time_stretch')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "time_stretch",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_factor": 0.8,
        "max_factor": 1.2
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=TimeStretchAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=TimeStretchAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def gaussian_v1(x, args, sr=16000, audio_path=None):
    """
    Adds Gaussian noise with mean 0 and a standard
    deviation randomly selected between 0.01 and 0.2 to the audio.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'gaussian_noise_0.01_0.2', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'gaussian_noise_0.01_0.2')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "guassianv1_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_std_dev": 0.01,
        "max_std_dev": 0.2,
        "mean": 0
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=GaussianAugmentorV1, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=GaussianAugmentorV1, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform

def gaussian_1(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with gaussian noise in the range of 0.001 to 0.015
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'gaussian_noise', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'gaussian_noise')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "guassian_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_amplitude": 0.001,
        "max_amplitude": 0.015
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=GaussianAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            # Create the directory if it doesn't exist
            os.makedirs(os.path.dirname(aug_audio_path), exist_ok=True)
            audio_transform(
                filepath=audio_path, aug_type=GaussianAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def gaussian_2(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with gaussian noise in the range of 0.001 to 0.015
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'gaussian_noise', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'gaussian_noise')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "guassian_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_amplitude": 0.00001,
        "max_amplitude": 0.00015
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=GaussianAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=GaussianAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def gaussian_2_5(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with gaussian noise in the range of 0.001 to 0.015
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'gaussian_noise', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'gaussian_noise')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "guassian_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_amplitude": 0.000002,
        "max_amplitude": 0.00003
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=GaussianAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=GaussianAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def gaussian_3(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with gaussian noise in the range of 0.001 to 0.015
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'gaussian_noise', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'gaussian_noise')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "guassian_noise",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "min_amplitude": 0.000001,
        "max_amplitude": 0.000015
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=GaussianAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=GaussianAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def copy_paste_r(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with copy paste of 80% of the audio, frame size is 800 samples
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'copy_paste', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'copy_paste')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "copy_paste",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "frame_size": 0,
        "shuffle_ratio": random.uniform(0.3, 1)
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=CopyPasteAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=CopyPasteAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def copy_paste_80(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with copy paste of 80% of the audio, frame size is 800 samples
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'copy_paste', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'copy_paste')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)
    config = {
        "aug_type": "copy_paste",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "frame_size": 800,
        "shuffle_ratio": 0.8
    }
    if (args.online_aug):
        waveform = audio_transform(
            filepath=audio_path, aug_type=CopyPasteAugmentor, config=config, online=True)
        # waveform,_ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            audio_transform(
                filepath=audio_path, aug_type=CopyPasteAugmentor, config=config, online=False)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def masking(x, args, sr=16000, audio_path=None):
    """
    Apply frequency and time masking to the audio file.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'masking', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'masking')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "masking",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "F": 27,
        "num_frequency_masks": 2,
        "T": 100,
        "p": 1.0,
        "num_time_masks": 2
    }

    if args.online_aug:
        waveform = audio_transform(
            filepath=audio_path, aug_type=MaskingAugmentor, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            augmentor = MaskingAugmentor(config)
            augmentor.load(audio_path)
            augmentor.transform()
            augmentor.save(aug_audio_path)
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def time_swap(x, args, sr=16000, audio_path=None):
    """
    Apply time swapping to the audio file.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'time_swap', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'time_swap')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "time_swap",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "T": 40,
        "num_swaps": 1
    }

    if args.online_aug:
        waveform = audio_transform(
            filepath=audio_path, aug_type=TimeSwapAugmentor, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            augmentor = TimeSwapAugmentor(config)
            augmentor.load(audio_path)
            augmentor.transform()
            augmentor.save()
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def freq_swap(x, args, sr=16000, audio_path=None):
    """
    Apply frequency swapping to the audio file.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'freq_swap', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'freq_swap')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "freq_swap",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "F": 7,
        "num_swaps": 1
    }

    if args.online_aug:
        waveform = audio_transform(
            filepath=audio_path, aug_type=FrequencySwapAugmentor, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            augmentor = FrequencySwapAugmentor(config)
            augmentor.load(audio_path)
            augmentor.transform()
            augmentor.save()
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def swapping(x, args, sr=16000, audio_path=None):
    """
    Apply time and frequency swapping to the audio file.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'swapping', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'swapping')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "swapping",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "T": 40,
        "F": 7
    }

    if args.online_aug:
        waveform = audio_transform(
            filepath=audio_path, aug_type=SwappingAugmentor, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            augmentor = SwappingAugmentor(config)
            augmentor.load(audio_path)
            augmentor.transform()
            augmentor.save()
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform


def linear_filter(x, args, sr=16000, audio_path=None):
    """
    Apply linear filter augmentation to the audio file.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'linear_filter', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'linear_filter')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "linear_filter",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "db_range": [-6, 6],
        "n_band": [3, 6],
        "min_bw": 6
    }

    if args.online_aug:
        waveform = audio_transform(
            filepath=audio_path, aug_type=LinearFilterAugmentor, config=config, online=True)
        return waveform
    else:
        if os.path.exists(aug_audio_path):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            augmentor = LinearFilterAugmentor(config)
            augmentor.load(audio_path)
            augmentor.transform()
            augmentor.save()
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
# --------------Offline only augmentation algorithms---------------------------##


def time_masking(x, args, sr=16000, audio_path=None):
    """
    Apply time masking to the audio file.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'time_masking', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'time_masking')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "time_masking",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "T": 100,
        "p": 1.0,
        "num_masks": 2
    }
    if os.path.exists(aug_audio_path):
        waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        # augmentor = TimeMaskingAugmentor(config)
        # augmentor.load(audio_path)
        # augmentor.transform()
        # augmentor.save()
        # waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        waveform, _ = librosa.load(audio_path, sr=sr, mono=True)
        return waveform


def frequency_masking(x, args, sr=16000, audio_path=None):
    """
    Apply frequency masking to the audio file.
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(
        aug_dir, 'frequency_masking', utt_id + '.wav')
    args.output_path = os.path.join(aug_dir, 'frequency_masking')
    args.out_format = 'wav'
    args.input_path = os.path.dirname(audio_path)

    config = {
        "aug_type": "frequency_masking",
        "output_path": args.output_path,
        "out_format": args.out_format,
        "F": 27,
        "num_masks": 2
    }
    # this aug do not support online augmentation
    if os.path.exists(aug_audio_path):
        waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        return waveform
    else:
        # augmentor = FrequencyMaskingAugmentor(config)
        # augmentor.load(audio_path)
        # augmentor.transform()
        # augmentor.save()
        # waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
        waveform, _ = librosa.load(audio_path, sr=sr, mono=True)
        return waveform


def _codec_roundtrip(audio_path, aug_path, intermediate_suffix):
    """Round-trip one file through a lossy codec into `aug_path`.

    Written as a helper because the per-codec copies of this logic shared three
    bugs, all of which fire together under a multi-worker dataloader:

    1. The intermediate file was named after the utterance alone, so two workers
       handling the same utterance wrote the same path -- and each deleted it when
       done. The MDT datamodule draws extra views from *other* utterances
       (num_additional_real/num_additional_spoof), so the same id genuinely does
       land in two workers at once. Observed: 81 files converted, then
       FileNotFoundError in worker 5.
    2. `os.system` return codes were discarded and ffmpeg ran with
       `-loglevel quiet`, so a failed conversion produced no error at all -- the
       traceback surfaced later and elsewhere, in librosa opening a missing file.
    3. The final file was written in place, so a reader could observe it
       half-written.

    Fixed by giving every attempt a private intermediate and final temp name
    (pid + monotonic counter), checking both conversions, and moving the result
    into place with os.replace, which is atomic on the same filesystem.
    """
    os.makedirs(os.path.dirname(aug_path), exist_ok=True)
    unique = f".{os.getpid()}.{next(_CODEC_SEQ)}"
    intermediate = aug_path + unique + intermediate_suffix
    staged = aug_path + unique + ".flac"
    try:
        for source, target in ((audio_path, intermediate), (intermediate, staged)):
            result = subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), str(target)],
                capture_output=True,
            )
            if result.returncode != 0 or not os.path.exists(target):
                raise RuntimeError(
                    f"ffmpeg failed converting {source} -> {target}: "
                    f"{result.stderr.decode('utf-8', 'replace')[:300]}"
                )
        os.replace(staged, aug_path)
    finally:
        for leftover in (intermediate, staged):
            if os.path.exists(leftover):
                os.remove(leftover)


def mp32flac(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with mp3 codec
    This codec is only available offline
    """
    # print('mp32flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_path = os.path.join(aug_dir, 'mp32flac', utt_id + '_from_mp3.flac')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        _codec_roundtrip(audio_path, aug_path, ".mp3")
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform

# Speex codec


def speex2flac_high_band_varied_bitrate(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with speex codec
    This codec is only available offline
    """
    # print('speex2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_folder_path = os.path.join(
        aug_dir, 'speex2flac_high_band_varied_bitrate')

    os.makedirs(aug_folder_path, exist_ok=True)

    aug_path = os.path.join(aug_folder_path, utt_id + '_from_speex_.flac')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        # Choice a random bitrate between 1.5 and 128 kbs
        bitrate = random.randrange(1500, 128000) / 1000
        spx_aug_path = aug_path.replace(".flac", ".ogg")
        os.system(
            f'ffmpeg -loglevel quiet -i {audio_path} -acodec libspeex -b:a {bitrate}k {spx_aug_path} -y')
        # using ffmpeg to convert speex to flac
        os.system(
            f'ffmpeg -loglevel quiet -i {spx_aug_path}  {aug_path} -y')
        # remove the speex file
        os.system(f'rm {spx_aug_path}')
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform


def speex2flac_low_band_varied_bitrate(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with speex codec
    This codec is only available offline
    """
    # print('speex2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_folder_path = os.path.join(
        aug_dir, 'speex2flac_low_band_varied_bitrate')
    downsample_sr = 8000
    upsample_sr = 16000

    os.makedirs(aug_folder_path, exist_ok=True)

    aug_path = os.path.join(aug_folder_path, utt_id + '_from_speex_.flac')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        # Choice a random bitrate between 5.75 and 34.20
        bitrate = random.randrange(1500, 128000) / 1000

        # Apply the speex codec
        spx_aug_path = aug_path.replace(".flac", ".ogg")
        os.system(
            f'ffmpeg -loglevel quiet -i {audio_path} -ar {downsample_sr} -acodec libspeex -b:a {bitrate}k {spx_aug_path} -y')
        os.system(
            f'ffmpeg -loglevel quiet -i {spx_aug_path} -ar {upsample_sr}  {aug_path} -y')

        # remove the speex file
        os.system(f'rm {spx_aug_path}')
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform


# END Speex codec

# OPUS codec
def opus2flac_high_band_varied_bitrate(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with opus codec
    This codec is only available offline
    """
    # print('opus2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_folder_path = os.path.join(
        aug_dir, 'opus2flac_high_band_varied_bitrate')
    upsample_sr = 16000
    os.makedirs(aug_folder_path, exist_ok=True)

    aug_path = os.path.join(aug_folder_path, utt_id + '_from_opus_.flac')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        # Choice a random bitrate between 1.5 and 128 kbs
        bitrate = random.randrange(1500, 128000) / 1000
        opus_aug_path = aug_path.replace(".flac", ".opus")
        os.system(
            f'ffmpeg -loglevel quiet -i {audio_path} -acodec libopus -b:a {bitrate}k {opus_aug_path} -y')
        # using ffmpeg to convert opus to flac
        os.system(
            f'ffmpeg -loglevel quiet -i {opus_aug_path} -ar {upsample_sr} -ac 1 -sample_fmt s16 -c:a flac {aug_path} -y')
        # remove the opus file
        os.system(f'rm {opus_aug_path}')
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform


def opus2flac_low_band_varied_bitrate(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with opus codec
    This codec is only available offline
    """
    # print('opus2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_folder_path = os.path.join(
        aug_dir, 'opus2flac_low_band_varied_bitrate')
    downsample_sr = 8000
    upsample_sr = 16000

    os.makedirs(aug_folder_path, exist_ok=True)

    aug_path = os.path.join(aug_folder_path, utt_id + '_from_opus_.flac')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        # Choice a random bitrate between 5.75 and 34.20
        bitrate = random.randrange(1500, 128000) / 1000

        # Apply the opus codec
        opus_aug_path = aug_path.replace(".flac", ".opus")
        os.system(
            f'ffmpeg -loglevel quiet -i {audio_path} -ar {downsample_sr} -acodec libopus -b:a {bitrate}k {opus_aug_path} -y')
        os.system(
            f'ffmpeg -loglevel quiet -i {opus_aug_path} -ar {upsample_sr} -ac 1 -sample_fmt s16 -c:a flac {aug_path}  -y')

        # remove the opus file
        os.system(f'rm {opus_aug_path}')
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
# END OPUS codec


def ogg2flac(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with ogg codec
    This codec is only available offline
    """
    # print('ogg2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_path = os.path.join(aug_dir, 'ogg2flac', utt_id + '_from_ogg.flac')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        _codec_roundtrip(audio_path, aug_path, ".ogg")
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform


def nonspeechtrim(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with non-speech trimming beginning and end
    This augmentation is only available offline
    """
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_path = os.path.join(aug_dir, 'nonspeechtrim', utt_id + '.wav')

    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        # Alert ERROR and stop the process
        # print("Error: nonspeech trimming is only available offline\n Please convert to oog your data before running the script")
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
        waveform = librosa.effects.trim(y, top_db=10)[0]
        sf.write(aug_path, waveform, sr, subtype='PCM_16')
        return waveform


def griffinlim_downsample(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with neural codec
    This codec is only available offline
    """
    # print('ogg2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_path = os.path.join(aug_dir, 'griffinlim_downsample', utt_id + '.wav')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        y, sr = librosa.load(audio_path, sr=sr, mono=True)
        # downsample to 8000
        y = librosa.resample(y, orig_sr=sr, target_sr=8000)
        y = librosa.resample(y, orig_sr=8000, target_sr=16000)
        # Griffin-Lim
        # print("D1")
        S = np.abs(librosa.stft(y))
        # print("D2")
        y_inv = librosa.griffinlim(S)
        sf.write(aug_path, y_inv, sr, subtype='PCM_16')
        return y_inv


def librosa_downsample(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with neural codec
    This codec is only available offline
    """
    # print('ogg2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_path = os.path.join(aug_dir, 'librosa_downsample', utt_id + '.wav')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        y, sr = librosa.load(audio_path, sr=sr, mono=True)
        # downsample to 8000
        y = librosa.resample(y, orig_sr=sr, target_sr=8000)
        y = librosa.resample(y, orig_sr=8000, target_sr=16000)
        sf.write(aug_path, y, sr, subtype='PCM_16')
        return y


def lowpass_hifigan_asvspoof5(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with neural codec
    This codec is only available offline
    """
    # print('ogg2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_path = os.path.join(
        aug_dir, 'lowpass_hifigan_asvspoof5', utt_id + '.wav')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        # just load the original audio
        return x


def lowpass_hifigan(x, args, sr=16000, audio_path=None):
    """
    Augment the audio with neural codec
    This codec is only available offline
    """
    # print('ogg2flac: audio_path:', audio_path)
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_path = os.path.join(aug_dir, 'lowpass_hifigan', utt_id + '.wav')
    # check if the augmented file exists
    if (os.path.exists(aug_path)):
        waveform, _ = librosa.load(aug_path, sr=sr, mono=True)
        return waveform
    else:
        # just load the original audio
        return x

# --------------RawBoost data augmentation algorithms---------------------------##


def RawBoost12(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'RawBoost12', utt_id + '.wav')
    if args.online_aug:
        return process_Rawboost_feature(x, sr, args, algo=5)
    else:
        # check if the augmented file exists
        if (os.path.exists(aug_audio_path)):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            waveform = process_Rawboost_feature(x, sr, args, algo=5)
            # save the augmented file,waveform in np array
            sf.write(aug_audio_path, waveform, sr, subtype='PCM_16')
            return waveform


def RawBoostFull(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'RawBoostFull', utt_id + '.wav')
    if args.online_aug:
        return process_Rawboost_feature(x, sr, args, algo=4)
    else:
        # check if the augmented file exists
        if (os.path.exists(aug_audio_path)):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            waveform = process_Rawboost_feature(x, sr, args, algo=5)
            # save the augmented file,waveform in np array
            sf.write(aug_audio_path, waveform, sr, subtype='PCM_16')
            return waveform


def RawBoostdf(x, args, sr=16000, audio_path=None):
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]

    if args.online_aug:
        return process_Rawboost_feature(x, sr, args, algo=3)
    else:
        # check if the augmented file exists
        aug_audio_path = os.path.join(aug_dir, 'RawBoostdf', utt_id + '.wav')
        if (os.path.exists(aug_audio_path)):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            waveform = process_Rawboost_feature(x, sr, args, algo=3)
            # save the augmented file,waveform in np array
            sf.write(aug_audio_path, waveform, sr, subtype='PCM_16')
            return waveform


def RawBoostFull(x, args, sr=16000, audio_path=None):
    '''
        Apply all 3 algo. together in series (1+2+3)
    '''
    aug_dir = args.aug_dir
    utt_id = os.path.basename(audio_path).split('.')[0]
    aug_audio_path = os.path.join(aug_dir, 'RawBoostFull', utt_id + '.wav')
    if args.online_aug:
        return process_Rawboost_feature(x, sr, args, algo=4)
    else:
        # check if the augmented file exists
        if (os.path.exists(aug_audio_path)):
            waveform, _ = librosa.load(aug_audio_path, sr=sr, mono=True)
            return waveform
        else:
            waveform = process_Rawboost_feature(x, sr, args, algo=4)
            # save the augmented file,waveform in np array
            sf.write(aug_audio_path, waveform, sr, subtype='PCM_16')
            return waveform


def process_Rawboost_feature(feature, sr, args, algo):

    # Data process by Convolutive noise (1st algo)
    if algo == 1:

        feature = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                        args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin, args.maxBiasLinNonLin, sr)

    # Data process by Impulsive noise (2nd algo)
    elif algo == 2:

        feature = ISD_additive_noise(feature, args.P, args.g_sd)

    # Data process by coloured additive noise (3rd algo)
    elif algo == 3:

        feature = SSI_additive_noise(feature, args.SNRmin, args.SNRmax, args.nBands, args.minF,
                                     args.maxF, args.minBW, args.maxBW, args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr)

    # Data process by all 3 algo. together in series (1+2+3)
    elif algo == 4:

        feature = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                        args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin, args.maxBiasLinNonLin, sr)
        feature = ISD_additive_noise(feature, args.P, args.g_sd)
        feature = SSI_additive_noise(feature, args.SNRmin, args.SNRmax, args.nBands, args.minF,
                                     args.maxF, args.minBW, args.maxBW, args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr)

    # Data process by 1st two algo. together in series (1+2)
    elif algo == 5:

        feature = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                        args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin, args.maxBiasLinNonLin, sr)
        feature = ISD_additive_noise(feature, args.P, args.g_sd)

    # Data process by 1st and 3rd algo. together in series (1+3)
    elif algo == 6:

        feature = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                        args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin, args.maxBiasLinNonLin, sr)
        feature = SSI_additive_noise(feature, args.SNRmin, args.SNRmax, args.nBands, args.minF,
                                     args.maxF, args.minBW, args.maxBW, args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr)

    # Data process by 2nd and 3rd algo. together in series (2+3)
    elif algo == 7:

        feature = ISD_additive_noise(feature, args.P, args.g_sd)
        feature = SSI_additive_noise(feature, args.SNRmin, args.SNRmax, args.nBands, args.minF,
                                     args.maxF, args.minBW, args.maxBW, args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr)

    # Data process by 1st two algo. together in Parallel (1||2)
    elif algo == 8:

        feature1 = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                         args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin, args.maxBiasLinNonLin, sr)
        feature2 = ISD_additive_noise(feature, args.P, args.g_sd)

        feature_para = feature1+feature2
        feature = normWav(feature_para, 0)  # normalized resultant waveform

    # original data without Rawboost processing
    else:

        feature = feature

    return feature
