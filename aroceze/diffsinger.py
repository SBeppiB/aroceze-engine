"""Export Dataset V2 to DiffSinger's acoustic raw-data format."""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

from .phonemes import ALL_SYMBOLS
from .validate import validate_dataset_v2


_DIFFSINGER_PHONES = ("AP", "SP")


def export_diffsinger_dataset(
        dataset_dir: str | Path, output_dir: str | Path
) -> dict:
    """Copy a Dataset V2 into DiffSinger's ``wavs`` + ``transcriptions.csv`` layout.

    The source is read-only. Export-only AP/SP tokens have zero duration so
    they satisfy DiffSinger's phoneme coverage check without changing audio.
    """
    source = Path(dataset_dir).resolve()
    output = Path(output_dir).resolve()
    if not source.is_dir():
        raise ValueError(f"Dataset V2 directory not found: {source}")
    if output == source or source in output.parents:
        raise ValueError("Output directory must be outside the source Dataset V2 directory")

    metadata_path = source / "metadata.jsonl"
    if not metadata_path.is_file():
        raise ValueError(f"Dataset V2 metadata not found: {metadata_path}")

    records = []
    names = set()
    ids = set()
    wav_paths = []
    with metadata_path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid metadata JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Metadata line {line_number} must contain an object")

            record_id = record.get("id")
            if record_id is None:
                raise ValueError(f"Metadata line {line_number} has no id")
            id_key = json.dumps(record_id, sort_keys=True)
            if id_key in ids:
                raise ValueError(f"Duplicate Dataset V2 entry id: {record_id}")
            ids.add(id_key)

            relative_wav = Path(record.get("file", ""))
            if relative_wav.is_absolute() or relative_wav.suffix.lower() != ".wav":
                raise ValueError(f"Invalid WAV path on metadata line {line_number}")
            source_wav = (source / relative_wav).resolve()
            if source not in source_wav.parents:
                raise ValueError(f"WAV path escapes Dataset V2 directory on line {line_number}")
            name = relative_wav.stem
            if not name:
                raise ValueError(f"Invalid WAV name on metadata line {line_number}")
            if name.casefold() in names:
                raise ValueError(f"Duplicate DiffSinger entry name: {name}")
            names.add(name.casefold())
            if not source_wav.is_file():
                raise ValueError(f"Missing WAV file for Dataset V2 entry {name}: {source_wav}")

            events = record.get("events")
            if not isinstance(events, list) or not events:
                raise ValueError(f"Dataset V2 entry {name} has no events")
            phones = []
            durations = []
            for event in events:
                if not isinstance(event, dict):
                    raise ValueError(f"Invalid event in Dataset V2 entry {name}")
                phone = event.get("phoneme")
                if phone not in ALL_SYMBOLS:
                    raise ValueError(f"Unknown Aroceze phoneme in entry {name}: {phone!r}")
                duration = event.get("duration_s")
                if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                        or not math.isfinite(duration) or duration <= 0):
                    raise ValueError(f"Invalid duration in Dataset V2 entry {name}: {duration!r}")
                phones.append(phone)
                durations.append(float(duration))

            source_phones = record.get("phonemes")
            if (not isinstance(source_phones, str)
                    or len(source_phones) != len(phones)
                    or source_phones != "".join(phones)):
                raise ValueError(f"Phoneme count or sequence mismatch in Dataset V2 entry {name}")

            records.append((name, phones, durations))
            wav_paths.append((source_wav, name))

    if not records:
        raise ValueError("Dataset V2 metadata contains no entries")

    report = validate_dataset_v2(source)
    if not report.ok:
        details = [
            f"{failure['file']}: {failure['reason']}"
            for failure in report.failures[:10]
        ]
        details.extend(
            f"duplicate WAVs: {', '.join(group)}"
            for group in report.duplicate_groups[:10]
        )
        raise ValueError("Dataset V2 validation failed: " + "; ".join(details))

    wav_output = output / "wavs"
    wav_output.mkdir(parents=True, exist_ok=True)
    with (output / "transcriptions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(("name", "ph_seq", "ph_dur"))
        for (name, phones, durations), (source_wav, _) in zip(records, wav_paths):
            shutil.copy2(source_wav, wav_output / f"{name}.wav")
            writer.writerow((
                name,
                " ".join((*phones, *_DIFFSINGER_PHONES)),
                " ".join((*map(str, durations), "0", "0")),
            ))

    return {"files": len(records), "output_dir": str(output)}
