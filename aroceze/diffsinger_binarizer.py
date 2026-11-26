"""Aroceze-side DiffSinger acoustic binarizer.

Subclasses DiffSinger's ``AcousticBinarizer`` so that unvoiced phoneme items
are retained with F0 = 0 instead of being silently discarded when
``uv.all()`` is true. DiffSinger itself is not modified.

F0 = 0 is DiffSinger's own unvoiced marker (see
``modules/fastspeech/acoustic_encoder.py``: ``f0_mel = (1 + f0 / 700).log()``,
which yields 0 for F0 = 0). It is not an artificial pitch value.
"""

from __future__ import annotations

import os

import librosa
import numpy as np
import torch

# DiffSinger is expected to be on sys.path (see scripts/binarize.py).
from preprocessing.acoustic_binarizer import AcousticBinarizer
from modules.pe import get_pitch_extractor
from utils.binarizer_utils import (
    get_mel_torch,
    get_mel2ph_torch,
    get_energy_librosa,
    get_breathiness,
    get_voicing,
    get_tension_base_harmonic,
    get_smoothing_conv,
)
from utils.decomposed_waveform import DecomposedWaveform
from utils.hparams import hparams
from modules.fastspeech.tts_modules import LengthRegulator


class UnvoicedSafeAcousticBinarizer(AcousticBinarizer):
    """AcousticBinarizer that keeps all-unvoiced items with F0 = 0."""

    @torch.no_grad()
    def process_item(self, item_name, meta_data, binarization_args):
        waveform, _ = librosa.load(
            meta_data["wav_fn"], sr=hparams["audio_sample_rate"], mono=True
        )
        mel = get_mel_torch(
            waveform, hparams["audio_sample_rate"],
            num_mel_bins=hparams["audio_num_mel_bins"],
            hop_size=hparams["hop_size"], win_size=hparams["win_size"],
            fft_size=hparams["fft_size"], fmin=hparams["fmin"],
            fmax=hparams["fmax"], device=self.device,
        )
        length = mel.shape[0]
        seconds = length * hparams["hop_size"] / hparams["audio_sample_rate"]
        processed_input = {
            "name": item_name,
            "wav_fn": meta_data["wav_fn"],
            "spk_id": meta_data["spk_id"],
            "spk_name": meta_data["spk_name"],
            "seconds": seconds,
            "length": length,
            "mel": mel,
            "languages": np.array(meta_data["lang_seq"], dtype=np.int64),
            "tokens": np.array(meta_data["ph_seq"], dtype=np.int64),
            "ph_dur": np.array(meta_data["ph_dur"]).astype(np.float32),
            "ph_text": meta_data["ph_text"],
        }

        processed_input["mel2ph"] = get_mel2ph_torch(
            self.lr, torch.from_numpy(processed_input["ph_dur"]), length,
            self.timestep, device=self.device,
        ).cpu().numpy()

        pitch_extractor = get_pitch_extractor(
            hparams["pe"], hparams["pe_ckpt"], device=self.device
        )
        gt_f0, uv = pitch_extractor.get_pitch(
            waveform, samplerate=hparams["audio_sample_rate"], length=length,
            hop_size=hparams["hop_size"], f0_min=hparams["f0_min"],
            f0_max=hparams["f0_max"], interp_uv=False,
        )
        if uv.all():
            # Unvoiced item: represent F0 as 0 (unvoiced marker), do not skip.
            gt_f0 = np.zeros_like(gt_f0, dtype=np.float32)
        processed_input["f0"] = gt_f0.astype(np.float32)

        if self.need_energy:
            energy = get_energy_librosa(
                waveform, length, hop_size=hparams["hop_size"],
                win_size=hparams["win_size"],
            ).astype(np.float32)
            energy_smooth = get_smoothing_conv(
                round(hparams["energy_smooth_width"] / self.timestep), self.device
            )
            energy = energy_smooth(
                torch.from_numpy(energy).to(self.device)[None]
            )[0]
            processed_input["energy"] = energy.cpu().numpy()

        dec_waveform = DecomposedWaveform(
            waveform, samplerate=hparams["audio_sample_rate"],
            f0=gt_f0 * ~uv, hop_size=hparams["hop_size"],
            fft_size=hparams["fft_size"], win_size=hparams["win_size"],
            algorithm=hparams["hnsep"],
        ) if (self.need_breathiness or self.need_voicing or self.need_tension) else None

        if self.need_breathiness:
            breathiness = get_breathiness(dec_waveform, None, None, length=length)
            breathiness_smooth = get_smoothing_conv(
                round(hparams["breathiness_smooth_width"] / self.timestep), self.device
            )
            breathiness = breathiness_smooth(
                torch.from_numpy(breathiness).to(self.device)[None]
            )[0]
            processed_input["breathiness"] = breathiness.cpu().numpy()

        if self.need_voicing:
            voicing = get_voicing(dec_waveform, None, None, length=length)
            voicing_smooth = get_smoothing_conv(
                round(hparams["voicing_smooth_width"] / self.timestep), self.device
            )
            voicing = voicing_smooth(
                torch.from_numpy(voicing).to(self.device)[None]
            )[0]
            processed_input["voicing"] = voicing.cpu().numpy()

        if self.need_tension:
            tension = get_tension_base_harmonic(
                dec_waveform, None, None, length=length, domain="logit"
            )
            tension_smooth = get_smoothing_conv(
                round(hparams["tension_smooth_width"] / self.timestep), self.device
            )
            tension = tension_smooth(
                torch.from_numpy(tension).to(self.device)[None]
            )[0]
            if tension.isnan().any():
                print("Error:", item_name)
                print(tension)
                return None
            processed_input["tension"] = tension.cpu().numpy()

        if hparams["use_key_shift_embed"]:
            processed_input["key_shift"] = 0.0
        if hparams["use_speed_embed"]:
            processed_input["speed"] = 1.0

        return processed_input
