import tarfile
import yaml
from pathlib import PurePosixPath, Path
from collections import defaultdict
import shutil
import re
import csv
import numpy as np
import soundfile as sf
import random
from itertools import combinations

random.seed(2137)

# Ustawienia
SELECTED_INSTRUMENTS = set()

SEGMENT_LENGTH = 4.0
ENERGY_THRESHOLD = 0.05
NOISE_LEVEL = 0.0

TARGET_PER_CATEGORY = 100

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

instruments = sorted(SELECTED_INSTRUMENTS)

# Ścieżki

BASE_DIR = Path(__file__).resolve().parent
ARCHIVE = BASE_DIR / "slakh2100_flac_redux.tar.gz"

METADATA_DIR = BASE_DIR / "metadata"
SOUND_DIR = BASE_DIR / "clean_sounds"

TRACK_DIR = BASE_DIR / "tracks"
SEGMENTS_DIR = BASE_DIR / "generated_segments"

INSTRUMENTS_CSV = BASE_DIR / "instrumenty.csv"
SEGMENTS_CSV = SEGMENTS_DIR / "instrumenty.csv"

COMBINATIONS_DIR = BASE_DIR / "generated_combinations"
SUMMARY_CSV = COMBINATIONS_DIR / "plan_generowania_licznosci.csv"

PLAN_CSV = COMBINATIONS_DIR / "plan_generowania.csv"
LABELS_CSV = COMBINATIONS_DIR / "etykiety.csv"

NOISE_DIR = COMBINATIONS_DIR if NOISE_LEVEL == 0 else BASE_DIR / "noisy_sounds"

DATASET_DIR = BASE_DIR / "dataset"

TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

# 1. Ekstrakcja metadanych

def extract_metadata():
    """
    Ekstrahuje pliki metadata.yaml z archiwum Slakh2100.

    Przegląda zawartość archiwum TAR.GZ i wyszukuje pliki o nazwie
    metadata.yaml. Zachowuje ich strukturę katalogów i zapisuje je
    w katalogu METADATA_DIR.
    """
    print("Ekstrakcja metadanych.")

    with tarfile.open(ARCHIVE, "r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)

            if member.isfile() and path.name == "metadata.yaml":
                destination = METADATA_DIR.joinpath(*path.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)

                with archive.extractfile(member) as source:
                    destination.write_bytes(source.read())

    print("Ekstrakcja metadanych zakończona.")


# 2. Wyszukiwanie utworów zawierających wybrane instrumenty

def find_matched_tracks(metadata_files):
    """
    Wyszukuje utwory zawierające co najmniej jeden wybrany instrument.

    Dla każdego pliku metadata.yaml odczytuje informacje o ścieżkach
    MIDI i sprawdza, czy ich instrument znajduje się w zbiorze
    SELECTED_INSTRUMENTS.

    Dla znalezionych ścieżek zapisuje identyfikator stemu, nazwę
    instrumentu oraz lokalizację metadanych.

    Zwraca listę utworów zawierających przynajmniej jeden wybrany
    instrument wraz z odpowiadającymi im ścieżkami.
    """
    matched_tracks = []

    for metadata_path in metadata_files:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = yaml.safe_load(f) or {}

        stems = metadata.get("stems", {})
        matches = []

        for stem_id, stem_info in stems.items():
            instrument = stem_info.get("midi_program_name")

            if instrument not in SELECTED_INSTRUMENTS:
                continue

            matches.append({
                "stem_id": stem_id,
                "instrument": instrument,
                "is_drum": stem_info.get("is_drum", False),
                "metadata_path": metadata_path,
                "audio_dir": metadata.get("audio_dir"),
            })

        if matches:
            matched_tracks.append({
                "metadata_path": metadata_path,
                "metadata": metadata,
                "matches": matches,
            })

    print("Liczba plików metadata.yaml:", len(metadata_files))
    print("Utwory zawierające wybrane instrumenty:", len(matched_tracks))
    print(
        "Liczba pasujących ścieżek:",
        sum(len(track["matches"]) for track in matched_tracks)
    )

    return matched_tracks

# 3. Ekstrakcja wybranych plików FLAC

def copy_selected_audio(matched_tracks):
    """
    Ekstrahuje z archiwum pliki FLAC odpowiadające wybranym instrumentom.

    Na podstawie wyników funkcji find_matched_tracks() tworzy listę
    ścieżek plików audio, które należy wyodrębnić z archiwum.

    Następnie przegląda archiwum w trybie strumieniowym i kopiuje
    znalezione pliki FLAC do katalogu SOUND_DIR, zachowując strukturę
    katalogów utworów.
    """
    print("Rozpoczęto ekstrakcję plików.")

    targets = {}

    for track in matched_tracks:
        metadata_path = track["metadata_path"]
        relative_dir = metadata_path.parent.relative_to(METADATA_DIR)

        for match in track["matches"]:
            instrument = match["instrument"]

            if instrument not in SELECTED_INSTRUMENTS:
                continue

            stem_id = match["stem_id"]

            archive_path = (
                f"{relative_dir.as_posix()}/stems/{stem_id}.flac"
            ).lower()

            targets[archive_path] = {
                "relative_dir": relative_dir,
                "stem_id": stem_id,
                "instrument": instrument,
            }

    found = set()

    if targets:
        with tarfile.open(ARCHIVE, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue

                archive_name = member.name.replace("\\", "/").removeprefix("./")
                key = archive_name.lower()

                if key not in targets or key in found:
                    continue

                target = targets[key]
                relative_dir = target["relative_dir"]
                stem_id = target["stem_id"]
                instrument = target["instrument"]

                output_dir = SOUND_DIR / relative_dir / "stems"
                output_dir.mkdir(parents=True, exist_ok=True)

                output_path = output_dir / f"{stem_id}.flac"

                source = tar.extractfile(member)

                if source is None:
                    continue

                with source, output_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

                found.add(key)

    print("Zakończono ekstrakcję plików.")


# 4. Tworzenie instrumenty.csv

def create_instruments_csv(metadata_files):
    """
    Tworzy plik instrumenty.csv zawierający informacje o instrumentach
    występujących w poszczególnych utworach.

    Dla każdego utworu odczytuje metadane i sprawdza, czy występują
    w nim instrumenty należące do SELECTED_INSTRUMENTS.

    Każdy wiersz odpowiada jednemu utworowi, a kolumny zawierają
    identyfikator utworu oraz zmienne binarne określające obecność
    poszczególnych instrumentów.
    """
    csv_rows = []

    for metadata_path in metadata_files:

        track_dir = next(
            (
                parent for parent in metadata_path.parents
                if re.fullmatch(r"Track\d+", parent.name)
            ),
            None,
        )

        if track_dir is None:
            continue

        track_name = track_dir.name

        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = yaml.safe_load(f) or {}

        stems = metadata.get("stems", {})

        instrument_stems = {
            instrument: []
            for instrument in SELECTED_INSTRUMENTS
        }

        for stem_id, stem_info in stems.items():
            instrument = stem_info.get("midi_program_name")

            if instrument in instrument_stems:
                instrument_stems[instrument].append(stem_id)

        row = {"Track": track_name}

        for instrument in SELECTED_INSTRUMENTS:
            row[instrument] = int(bool(instrument_stems[instrument]))

        csv_rows.append(row)

    fieldnames = ["Track"] + instruments

    with INSTRUMENTS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Liczba utworów w CSV: {len(csv_rows)}")
    print(f"Plik CSV: {INSTRUMENTS_CSV}")

# 5. Segmentacja plików audio

def segment_audio(metadata_files):
    """
    Dzieli nagrania wybranych instrumentów na segmenty o stałej długości.

    Dla każdego utworu odczytuje metadane i wczytuje pliki FLAC
    odpowiadające wybranym instrumentom.

    Dla każdego instrumentu oblicza średnią energię kolejnych
    pełnych segmentów. Na tej podstawie wyznacza próg aktywności
    jako iloczyn ENERGY_THRESHOLD i średniej energii segmentów
    niebędących ciszą.

    Następnie dzieli nagrania na pełne segmenty o długości
    SEGMENT_LENGTH. Niepełny fragment na końcu nagrania jest pomijany.

    Dla każdego segmentu sprawdza, które instrumenty są aktywne,
    porównując średnią energię segmentu z wyznaczonym progiem.
    Segmenty, w których nie wykryto żadnego aktywnego instrumentu,
    są pomijane.

    Aktywne fragmenty zapisuje w osobnych plikach FLAC, zachowując
    strukturę katalogów według utworów i czasu rozpoczęcia segmentu.

    Tworzy również plik CSV zawierający identyfikator utworu,
    przedział czasowy segmentu, ścieżkę do przykładowego pliku audio
    oraz binarne etykiety obecności poszczególnych instrumentów.
    """
    csv_columns = [
        "track_name",
        "segment_start_s",
        "segment_end_s",
        "audio_file",
    ] + instruments

    csv_rows = []

    for metadata_path in metadata_files:

        track_dir = next(
            (
                parent for parent in metadata_path.parents
                if re.fullmatch(r"Track\d+", parent.name)
            ),
            None,
        )

        if track_dir is None:
            continue

        track_name = track_dir.name

        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = yaml.safe_load(f) or {}

        stems = metadata.get("stems", {})

        relative_dir = metadata_path.parent.relative_to(METADATA_DIR)
        stems_dir = SOUND_DIR / relative_dir / "stems"

        instrument_stems = {}

        for instrument in instruments:
            stem_id = next(
                (
                    stem_id
                    for stem_id, info in stems.items()
                    if info.get("midi_program_name") == instrument
                    and info.get("audio_rendered", True)
                ),
                None,
            )

            if stem_id is None:
                continue

            audio_path = stems_dir / f"{stem_id}.flac"

            if not audio_path.is_file():
                print(f"[BRAK FLAC] {track_name}: {audio_path}")
                continue

            audio, sr = sf.read(audio_path, dtype="float32")

            segment_samples = int(SEGMENT_LENGTH * sr)
            segment_data = []

            for start_sample in range(
                0,
                len(audio) - segment_samples + 1,
                segment_samples,
            ):
                end_sample = start_sample + segment_samples

                segment = audio[start_sample:end_sample]
                segment_mean = np.mean(segment ** 2)
                is_silent = np.all(segment == 0)

                segment_data.append(
                    {
                        "start_sample": start_sample,
                        "end_sample": end_sample,
                        "mean_energy": segment_mean,
                        "is_silent": is_silent,
                    }
                )

            non_silent_energies = [
                segment["mean_energy"]
                for segment in segment_data
                if not segment["is_silent"]
            ]

            overall_mean = (
                np.mean(non_silent_energies)
                if non_silent_energies
                else 0.0
            )

            threshold = ENERGY_THRESHOLD * overall_mean

            instrument_stems[instrument] = {
                "audio": audio,
                "sr": sr,
                "threshold": threshold,
            }

        track_output_dir = SEGMENTS_DIR / track_name
        track_output_dir.mkdir(parents=True, exist_ok=True)

        all_stems = list(instrument_stems.values())

        sr = all_stems[0]["sr"]
        segment_samples = int(SEGMENT_LENGTH * sr)

        track_samples = len(all_stems[0]["audio"])

        for start_sample in range(
            0,
            track_samples - segment_samples + 1,
            segment_samples,
        ):
            end_sample = start_sample + segment_samples

            active_instruments = []
            instrument_labels = {
                instrument: 0
                for instrument in instruments
            }

            for instrument, stem in instrument_stems.items():
                segment = stem["audio"][start_sample:end_sample].copy()

                if len(segment) == 0 or np.all(segment == 0):
                    continue

                segment_mean = np.mean(segment ** 2)

                if segment_mean >= stem["threshold"]:
                    instrument_labels[instrument] = 1
                    active_instruments.append((instrument, segment))

            if not active_instruments:
                continue

            start_seconds = start_sample / sr
            end_seconds = end_sample / sr

            segment_dir = track_output_dir / str(int(start_seconds))
            segment_dir.mkdir(parents=True, exist_ok=True)

            for instrument, segment in active_instruments:
                output_path = segment_dir / f"{instrument}.flac"

                if output_path.exists():
                    continue

                peak = np.max(np.abs(segment))

                if peak > 1.0:
                    segment /= peak

                sf.write(
                    output_path,
                    segment,
                    sr,
                    format="FLAC",
                    subtype="PCM_16",
                )

            first_instrument = active_instruments[0][0]

            audio_filename = (
                f"{track_name}/{int(start_seconds)}/{first_instrument}.flac"
            )

            csv_rows.append({
                "track_name": track_name,
                "segment_start_s": start_seconds,
                "segment_end_s": end_seconds,
                "audio_file": audio_filename,
                **instrument_labels,
            })

        print(f"Przetworzono: {track_name}")

    # Zapis CSV z segmentami

    with SEGMENTS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Liczba zapisanych segmentów: {len(csv_rows)}")
    print(f"Zapisano plik CSV: {SEGMENTS_CSV}")

# 6. Tworzenie planu generowania kombinacji

def create_generation_plan():
    """
    Tworzy plan generowania nagrań zawierających różne kombinacje
    wybranych instrumentów.

    Najpierw losowo przypisuje całe utwory do zbiorów treningowego,
    walidacyjnego i testowego zgodnie z proporcjami TRAIN_RATIO,
    VALIDATION_RATIO i TEST_RATIO.

    Następnie przegląda segmenty każdego utworu i identyfikuje
    instrumenty obecne w poszczególnych fragmentach.

    Dla każdego segmentu tworzy wszystkie niepuste kombinacje
    występujących w nim instrumentów. Każda kombinacja stanowi
    osobną kategorię nagrań.

    W obrębie każdej kategorii usuwa powtarzające się przykłady,
    losowo wybiera maksymalnie TARGET_PER_CATEGORY fragmentów
    i rozdziela je pomiędzy trzy zbiory zgodnie z zadanymi proporcjami.

    Dla każdego wybranego przykładu zapisuje nazwę pliku wynikowego,
    przypisanie do zbioru, identyfikator utworu, czas rozpoczęcia
    segmentu, kombinację instrumentów oraz ścieżki do plików źródłowych.

    Zapisuje plan generowania w pliku PLAN_CSV, a zestawienie liczby
    dostępnych i zaplanowanych przykładów dla każdej kategorii
    w pliku SUMMARY_CSV.
    """
    COMBINATIONS_DIR.mkdir(parents=True, exist_ok=True)

    # Proporcje zbiorów
    ratios = {
        "train": TRAIN_RATIO,
        "validation": VALIDATION_RATIO,
        "test": TEST_RATIO,
    }

    if any(value < 0 for value in ratios.values()):
        raise ValueError("Proporcje nie mogą być ujemne.")

    if not np.isclose(sum(ratios.values()), 1.0):
        raise ValueError("Suma proporcji musi wynosić 1.0.")

    # Pobranie wszystkich dostępnych utworów
    track_dirs = sorted(
        path for path in SEGMENTS_DIR.iterdir()
        if path.is_dir() and path.name.startswith("Track")
    )

    track_names = [path.name for path in track_dirs]

    # Losowanie utworów
    random.shuffle(track_names)

    # Obliczenie liczby utworów przypadających na każdy zbiór
    exact_counts = {
        name: len(track_names) * ratio
        for name, ratio in ratios.items()
    }

    track_counts = {
        name: int(np.floor(count))
        for name, count in exact_counts.items()
    }

    remainder = len(track_names) - sum(track_counts.values())

    remainder_order = sorted(
        ratios,
        key=lambda name: exact_counts[name] - track_counts[name],
        reverse=True,
    )

    for name in remainder_order[:remainder]:
        track_counts[name] += 1

    # Przypisanie każdego utworu do konkretnego zbioru
    track_to_dataset = {}

    offset = 0

    for dataset_name in ("train", "validation", "test"):
        count = track_counts[dataset_name]

        for track_name in track_names[offset:offset + count]:
            track_to_dataset[track_name] = dataset_name

        offset += count

    print("Podział utworów:")

    for dataset_name in ("train", "validation", "test"):
        count = sum(
            split == dataset_name
            for split in track_to_dataset.values()
        )
        print(f"{dataset_name}: {count} utworów")

    # Zbieranie fragmentów z uwzględnieniem przynależności utworu
    examples_by_combo = defaultdict(
        lambda: defaultdict(list)
    )

    for track_dir in track_dirs:
        track_name = track_dir.name
        dataset_name = track_to_dataset[track_name]

        segment_dirs = sorted(
            (
                path for path in track_dir.iterdir()
                if path.is_dir() and path.name.isdigit()
            ),
            key=lambda path: int(path.name),
        )

        for segment_dir in segment_dirs:
            segment_start_s = int(segment_dir.name)

            instrument_files = {
                path.stem: path
                for path in segment_dir.glob("*.flac")
            }

            present_instruments = sorted(instrument_files)

            if not present_instruments:
                continue

            # Każdy niepusty podzbiór obecnych instrumentów.
            for size in range(1, len(present_instruments) + 1):
                for combo in combinations(present_instruments, size):
                    examples_by_combo[combo][dataset_name].append({
                        "track_name": track_name,
                        "segment_start_s": segment_start_s,
                        "source_files": [
                            str(
                                instrument_files[instrument].relative_to(
                                    SEGMENTS_DIR
                                )
                            )
                            for instrument in combo
                        ],
                    })

    # Przygotuj plan
    plan_rows = []
    category_summary = []

    all_instruments = sorted({
        instrument
        for combo in examples_by_combo
        for instrument in combo
    })

    for combo in sorted(examples_by_combo, key=lambda c: (len(c), c)):

        selected_by_split = {}

        # Rozdzielenie docelowej liczby przykładów proporcjonalnie pomiędzy zbiory
        desired_counts = {
            "train": int(round(TARGET_PER_CATEGORY * TRAIN_RATIO)),
            "validation": int(round(TARGET_PER_CATEGORY * VALIDATION_RATIO)),
            "test": int(round(TARGET_PER_CATEGORY * TEST_RATIO)),
        }

        # Korekta zaokrągleń
        difference = TARGET_PER_CATEGORY - sum(desired_counts.values())

        if difference:
            largest_split = max(
                desired_counts,
                key=lambda name: ratios[name]
            )
            desired_counts[largest_split] += difference

        available_count = 0
        for dataset_name in ("train", "validation", "test"):

            examples = examples_by_combo[combo][dataset_name]
            
            available_count += len(examples)
            
            random.shuffle(examples)

            selected_by_split[dataset_name] = examples[
                :desired_counts[dataset_name]
            ]

        category_name = " + ".join(combo)

        selected_examples = [
            (dataset_name, example)
            for dataset_name in ("train", "validation", "test")
            for example in selected_by_split[dataset_name]
        ]

        category_summary.append({
            "kombinacja": category_name,
            "dostepne_fragmenty": available_count,
            "zaplanowane_przyklady": len(selected_examples),
        })

        for dataset_name, example in selected_examples:
            track_name = example["track_name"]
            segment_start_s = example["segment_start_s"]

            # Unikalny numer kombinacji dla danego utworu i fragmentu.
            output_index = len(plan_rows)
            filename = (
                f"{track_name}_{segment_start_s}_{output_index}.flac"
            )

            row = {
                "output_file": filename,
                "dataset": dataset_name,
                "track_name": track_name,
                "segment_start_s": segment_start_s,
                "combination": category_name,
                "combination_size": len(combo),
                "source_files": " | ".join(example["source_files"]),
            }

            for instrument in all_instruments:
                row[instrument] = int(instrument in combo)

            plan_rows.append(row)

    # Zapis planu generowania.
    base_columns = [
        "output_file",
        "dataset",
        "track_name",
        "segment_start_s",
        "combination",
        "combination_size",
        "source_files",
    ]

    csv_columns = base_columns + all_instruments

    with open(PLAN_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(plan_rows)

    # Zapis liczności każdej kategorii.
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "kombinacja",
                "dostepne_fragmenty",
                "zaplanowane_przyklady",
            ],
        )
        writer.writeheader()
        writer.writerows(category_summary)

    print(f"Liczba kategorii obecnych w danych: {len(category_summary)}")
    print(f"Liczba zaplanowanych nagrań: {len(plan_rows)}")
    print(f"Plan zapisano w: {PLAN_CSV}")
    print(f"Liczności zapisano w: {SUMMARY_CSV}")

# 7. Generowanie nagrań i etykiet

def generate_combinations_audio():
    """
    Generuje nagrania zawierające zaplanowane kombinacje instrumentów
    oraz tworzy odpowiadające im etykiety.

    Odczytuje plan generowania z pliku PLAN_CSV. Dla każdego
    zaplanowanego przykładu wczytuje wskazane pliki FLAC
    z katalogu SEGMENTS_DIR.

    Nagrania źródłowe sumuje próbka po próbce, tworząc jedno
    nagranie zawierające daną kombinację instrumentów.

    Jeżeli amplituda otrzymanej sumy przekracza zakres [-1, 1],
    normalizuje nagranie przez podzielenie próbek przez maksymalną
    wartość bezwzględną amplitudy.

    Zapisuje wygenerowane nagrania w katalogu COMBINATIONS_DIR
    w formacie FLAC.

    Dla każdego nagrania tworzy etykiety binarne określające
    obecność poszczególnych instrumentów oraz zapisuje je
    w pliku LABELS_CSV.
    """
    COMBINATIONS_DIR.mkdir(parents=True, exist_ok=True)

    with open(PLAN_CSV, "r", newline="", encoding="utf-8-sig") as f:
        plan_rows = list(csv.DictReader(f))

    metadata_columns = {
        "output_file",
        "dataset",
        "track_name",
        "segment_start_s",
        "combination",
        "combination_size",
        "source_files",
    }

    instruments = [
        column
        for column in (plan_rows[0].keys() if plan_rows else [])
        if column not in metadata_columns
    ]

    label_rows = []

    for row in plan_rows:
        output_path = COMBINATIONS_DIR / row["output_file"]

        source_files = [
            SEGMENTS_DIR / path.strip()
            for path in row["source_files"].split("|")
            if path.strip()
        ]

        audio_parts = []
        sr = None

        for source_path in source_files:
            audio, sr = sf.read(source_path, dtype="float32")

            audio_parts.append(audio)

        max_length = max(len(audio) for audio in audio_parts)
        mix = np.zeros(max_length, dtype=np.float32)

        for audio in audio_parts:
            mix[:len(audio)] += audio

        peak = np.max(np.abs(mix))
        if peak > 1.0:
            mix /= peak

        sf.write(
            output_path,
            mix,
            sr,
            format="FLAC",
            subtype="PCM_16",
        )

        label_row = {
            "audio_file": row["output_file"],
            "dataset": row["dataset"],
        }

        for instrument in instruments:
            label_row[instrument] = int(row[instrument] == "1")

        label_rows.append(label_row)

    with open(LABELS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["audio_file", "dataset"] + instruments,
        )
        writer.writeheader()
        writer.writerows(label_rows)

    print(f"Wygenerowano nagrań: {len(label_rows)}")
    print(f"Zapisano etykiety: {LABELS_CSV}")

# 8. Dodawanie białego szumu
def add_white_noise():
    """
    Dodaje biały szum do wygenerowanych nagrań i tworzy przykłady
    zawierające wyłącznie biały szum.

    Wczytuje wszystkie nagrania FLAC z katalogu COMBINATIONS_DIR.
    Dla każdego nagrania generuje szum o rozkładzie normalnym
    ze średnią równą 0 i odchyleniem standardowym NOISE_LEVEL.

    Wygenerowany szum dodaje do sygnału oryginalnego, a następnie
    ogranicza amplitudę próbek do przedziału [-1, 1].

    Zaszumione nagrania zapisuje w katalogu NOISE_DIR.

    Dodatkowo generuje TARGET_PER_CATEGORY nagrań zawierających
    wyłącznie biały szum. Ich długość jest określona przez
    SEGMENT_LENGTH, a częstotliwość próbkowania jest pobierana
    z pierwszego wygenerowanego nagrania.

    W przypadku NOISE_LEVEL równego 0 generowany szum ma zerową
    amplitudę.
    """
    NOISE_DIR.mkdir(parents=True, exist_ok=True)

    # Dodawanie białego szumu do wygenerowanych fragmentów

    audio_files = sorted(COMBINATIONS_DIR.glob("*.flac"))

    for audio_path in audio_files:
        audio, sr = sf.read(audio_path, dtype="float32")

        noise = np.random.normal(
            0,
            NOISE_LEVEL,
            size=audio.shape
        ).astype(np.float32)

        noisy_audio = np.clip(audio + noise, -1.0, 1.0)

        output_path = NOISE_DIR / audio_path.name

        sf.write(
            output_path,
            noisy_audio,
            sr,
            format="FLAC",
            subtype="PCM_16"
        )

    # Generowanie nagrań zawierających wyłącznie biały szum

    if not audio_files:
        raise FileNotFoundError("Brak wygenerowanych plików FLAC.")

    sr = sf.info(audio_files[0]).samplerate
    num_samples = int(SEGMENT_LENGTH * sr)

    for i in range(1, TARGET_PER_CATEGORY + 1):
        white_noise = np.random.normal(
            0,
            NOISE_LEVEL,
            size=num_samples
        ).astype(np.float32)

        output_path = NOISE_DIR / f"Track00000_{i:05d}.flac"

        sf.write(
            output_path,
            white_noise,
            sr,
            format="FLAC",
            subtype="PCM_16"
        )

    print(f"Zapisano {len(audio_files)} zaszumionych nagrań.")
    print(f"Wygenerowano {TARGET_PER_CATEGORY} nagrań z białym szumem.")

# 9. Tworzenie zbioru danych

def create_dataset():
    """
    Tworzy końcowy zbiór danych podzielony na trzy podzbiory:
    treningowy, walidacyjny i testowy.

    Odczytuje plan generowania z pliku PLAN_CSV oraz etykiety
    z pliku LABELS_CSV.

    Dla każdego zaplanowanego nagrania odczytuje jego przypisanie
    do zbioru i kopiuje plik audio z katalogu NOISE_DIR
    do odpowiedniego katalogu zbioru danych.

    Następnie dodaje nagrania zawierające wyłącznie biały szum.
    Ich przypisanie do zbiorów odbywa się na podstawie proporcji
    TRAIN_RATIO, VALIDATION_RATIO i TEST_RATIO.

    Dla nagrań zawierających wyłącznie szum tworzy etykiety zerowe,
    oznaczające brak wszystkich wybranych instrumentów.

    Łączy etykiety wszystkich nagrań i zapisuje je w pliku
    dataset/etykiety.csv.

    Na końcu wyświetla liczbę i procentowy udział przykładów
    w każdym z trzech zbiorów.
    """
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    with open(PLAN_CSV, "r", newline="", encoding="utf-8-sig") as f:
        plan_rows = list(csv.DictReader(f))

    with open(LABELS_CSV, "r", newline="", encoding="utf-8-sig") as f:
        label_reader = csv.DictReader(f)
        label_rows = list(label_reader)
        label_columns = label_reader.fieldnames

    labels_by_file = {
        row["audio_file"]: row
        for row in label_rows
    }

    datasets = [
        ("train", TRAIN_DIR),
        ("validation", VALIDATION_DIR),
        ("test", TEST_DIR),
    ]

    all_label_rows = []

    for row in plan_rows:

        dataset_name = row["dataset"]

        dataset_dir = {
            "train": TRAIN_DIR,
            "validation": VALIDATION_DIR,
            "test": TEST_DIR,
        }[dataset_name]

        audio_file = row["output_file"]

        source_path = NOISE_DIR / audio_file
        destination_path = dataset_dir / audio_file

        destination_path.write_bytes(source_path.read_bytes())

        label = labels_by_file[audio_file].copy()

        all_label_rows.append(label)

    noise_files = sorted(NOISE_DIR.glob("Track00000_*.flac"))

    for i, noise_path in enumerate(noise_files):
        dataset_name = (
            "train" if i < len(noise_files) * TRAIN_RATIO
            else "validation" if i < len(noise_files) * (TRAIN_RATIO + VALIDATION_RATIO)
            else "test"
        )

        dataset_dir = {
            "train": TRAIN_DIR,
            "validation": VALIDATION_DIR,
            "test": TEST_DIR,
        }[dataset_name]

        shutil.copy2(noise_path, dataset_dir / noise_path.name)

        noise_label = {
            "audio_file": noise_path.name,
            "dataset": dataset_name,
        }

        for instrument in label_columns:
            if instrument not in ("audio_file", "dataset"):
                noise_label[instrument] = 0

        all_label_rows.append(noise_label)

    with open(
        DATASET_DIR / "etykiety.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=label_columns
        )

        writer.writeheader()
        writer.writerows(all_label_rows)

    total = len(all_label_rows)

    print(f"Wszystkie nagrania: {total}")

    for dataset_name, dataset_dir in datasets:

        count = sum(
            row["dataset"] == dataset_name
            for row in all_label_rows
        )

        percentage = count / total * 100 if total else 0

        print(
            f"{dataset_name}: {count} "
            f"({percentage:.2f}%)"
        )

        print(f"Folder: {dataset_dir}")

    print(f"Plik etykiet: {DATASET_DIR / 'etykiety.csv'}")

# Kontrola parametrów poprzedniego uruchomienia
 
STATE_CSV = BASE_DIR / "pipeline_state.csv"

def load_pipeline_state():
    """
    Zapisuje informacje o parametrach poszczególnych etapów
    przetwarzania danych.

    Przyjmuje słownik zawierający nazwy etapów oraz odpowiadające
    im podpisy parametrów.

    Zapisuje te informacje w pliku STATE_CSV, umożliwiając
    sprawdzenie przy kolejnym uruchomieniu, czy parametry
    danego etapu uległy zmianie.
    """
    if not STATE_CSV.exists():
        return {}

    with STATE_CSV.open("r", newline="", encoding="utf-8") as f:
        return {
            row["stage"]: row["signature"]
            for row in csv.DictReader(f)
        }

def save_pipeline_state(state):
    """
    Zapisuje informacje o parametrach poszczególnych etapów
    przetwarzania danych.

    Przyjmuje słownik zawierający nazwy etapów oraz odpowiadające
    im podpisy parametrów.

    Zapisuje te informacje w pliku STATE_CSV, umożliwiając
    sprawdzenie przy kolejnym uruchomieniu, czy parametry
    danego etapu uległy zmianie.
    """
    with STATE_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["stage", "signature"],
        )
        writer.writeheader()

        for stage, signature in state.items():
            writer.writerow({
                "stage": stage,
                "signature": signature,
            })

def stage_changed(state, stage, parameters):
    """Sprawdza, czy parametry etapu różnią się od zapisanych wcześniej."""
    signature = repr(parameters)
    return state.get(stage) != signature

def remove_directory(directory):
    """
    Usuwa wskazany katalog wraz z całą jego zawartością.

    Jeżeli katalog istnieje, usuwa go rekurencyjnie za pomocą
    shutil.rmtree(). Jeżeli nie istnieje, funkcja nie wykonuje
    żadnej operacji.
    """
    if directory.exists():
        shutil.rmtree(directory)

# Główna funkcja generowania danych

def generate_audio(
    SELECTED_INSTRUMENTS,
    SEGMENT_LENGTH,
    ENERGY_THRESHOLD,
    NOISE_LEVEL,
    TARGET_PER_CATEGORY,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO,
):
    """
    Uruchamia cały potok przygotowania danych audio na podstawie
    przekazanych parametrów.

    Aktualizuje globalne ustawienia dotyczące wybranych instrumentów,
    długości segmentów, progu energii, poziomu szumu, docelowej
    liczby przykładów oraz proporcji podziału zbiorów.

    Następnie wykonuje kolejne etapy przetwarzania:

    1. Ekstrakcję metadanych z archiwum Slakh2100.
    2. Wyszukiwanie utworów zawierających wybrane instrumenty.
    3. Ekstrakcję odpowiadających im plików audio.
    4. Tworzenie zestawienia instrumentów występujących w utworach.
    5. Segmentację nagrań i wyznaczanie etykiet aktywności instrumentów.
    6. Tworzenie planu generowania kombinacji instrumentów.
    7. Generowanie nagrań zawierających zaplanowane kombinacje.
    8. Dodawanie białego szumu, jeżeli NOISE_LEVEL jest większy od 0.
    9. Tworzenie końcowego zbioru treningowego, walidacyjnego i testowego.

    Przed wykonaniem poszczególnych etapów sprawdza, czy wymagane
    pliki i katalogi istnieją oraz czy parametry danego etapu
    uległy zmianie względem poprzedniego uruchomienia.

    Jeżeli etap wymaga ponownego wykonania, usuwa jego poprzednie
    wyniki i generuje je ponownie. W przeciwnym przypadku
    wykorzystuje istniejące dane.

    Na końcu zapisuje aktualny stan parametrów w pliku STATE_CSV.
    """
    global instruments
    global NOISE_DIR

    globals()["SELECTED_INSTRUMENTS"] = set(SELECTED_INSTRUMENTS)
    globals()["SEGMENT_LENGTH"] = SEGMENT_LENGTH
    globals()["ENERGY_THRESHOLD"] = ENERGY_THRESHOLD
    globals()["NOISE_LEVEL"] = NOISE_LEVEL
    globals()["TARGET_PER_CATEGORY"] = TARGET_PER_CATEGORY
    globals()["TRAIN_RATIO"] = TRAIN_RATIO
    globals()["VALIDATION_RATIO"] = VALIDATION_RATIO
    globals()["TEST_RATIO"] = TEST_RATIO

    instruments = sorted(SELECTED_INSTRUMENTS)

    NOISE_DIR = (
        COMBINATIONS_DIR
        if NOISE_LEVEL == 0
        else BASE_DIR / "noisy_sounds"
    )

    state = load_pipeline_state()

    # 1. Metadane

    metadata_rebuilt = False

    if not METADATA_DIR.exists() or not any(
        METADATA_DIR.rglob("metadata.yaml")
    ):
        if not ARCHIVE.exists():
            raise FileNotFoundError(f"Brakuje archiwum: {ARCHIVE}")

        remove_directory(METADATA_DIR)
        extract_metadata()
        metadata_rebuilt = True

    state["metadata"] = repr("metadata")

    metadata_files = sorted(
        METADATA_DIR.rglob("metadata.yaml")
    )

    matched_tracks = find_matched_tracks(metadata_files)

    # 2. Kopiowanie plików audio

    sound_parameters = (
        tuple(instruments),
    )

    sound_rebuilt = (
        not SOUND_DIR.exists()
        or not any(SOUND_DIR.rglob("*.flac"))
        or metadata_rebuilt
        or stage_changed(state, "sounds", sound_parameters)
    )

    if sound_rebuilt:
        if not ARCHIVE.exists():
            raise FileNotFoundError(f"Brakuje archiwum: {ARCHIVE}")

        remove_directory(SOUND_DIR)
        copy_selected_audio(matched_tracks)

    state["sounds"] = repr(sound_parameters)

    # 3. Plik instrumenty.csv

    instruments_parameters = tuple(instruments)

    if (
        not INSTRUMENTS_CSV.exists()
        or stage_changed(
            state,
            "instruments_csv",
            instruments_parameters,
        )
        or metadata_rebuilt
    ):
        create_instruments_csv(metadata_files)

    state["instruments_csv"] = repr(instruments_parameters)

    # 4. Segmentacja audio

    segments_parameters = (
        tuple(instruments),
        SEGMENT_LENGTH,
        ENERGY_THRESHOLD,
    )

    segments_rebuilt = (
        not SEGMENTS_DIR.exists()
        or not SEGMENTS_CSV.exists()
        or sound_rebuilt
        or stage_changed(
            state,
            "segments",
            segments_parameters,
        )
    )

    if segments_rebuilt:
        remove_directory(SEGMENTS_DIR)
        SEGMENTS_DIR.mkdir(parents=True)

        print("Rozpoczynam segmentację plików audio.")
        segment_audio(metadata_files)

    state["segments"] = repr(segments_parameters)

    # 5. Plan generowania i kombinacje audio

    combinations_parameters = (
        tuple(instruments),
        TARGET_PER_CATEGORY,
        TRAIN_RATIO,
        VALIDATION_RATIO,
        TEST_RATIO,
    )

    combinations_rebuilt = (
        not PLAN_CSV.exists()
        or not SUMMARY_CSV.exists()
        or not LABELS_CSV.exists()
        or not any(COMBINATIONS_DIR.glob("*.flac"))
        or segments_rebuilt
        or stage_changed(
            state,
            "combinations",
            combinations_parameters,
        )
    )

    if combinations_rebuilt:
        remove_directory(COMBINATIONS_DIR)
        COMBINATIONS_DIR.mkdir(parents=True)

        print("Tworzenie planu generowania.")
        create_generation_plan()

        generate_combinations_audio()

    state["combinations"] = repr(combinations_parameters)

    # 6. Dodawanie szumu

    noise_rebuilt = False

    if NOISE_LEVEL == 0:
        NOISE_DIR = COMBINATIONS_DIR

    else:
        noise_parameters = (NOISE_LEVEL, TARGET_PER_CATEGORY)

        combination_files = list(
            COMBINATIONS_DIR.glob("*.flac")
        )

        noise_rebuilt = (
            not NOISE_DIR.exists()
            or combinations_rebuilt
            or stage_changed(
                state,
                "noise",
                noise_parameters,
            )
            or not all(
                (NOISE_DIR / audio_path.name).exists()
                for audio_path in combination_files
            )
        )

        if noise_rebuilt:
            remove_directory(NOISE_DIR)
            add_white_noise()

        state["noise"] = repr(noise_parameters)

    # 7. Tworzenie zbioru danych

    dataset_parameters = (
        TRAIN_RATIO,
        VALIDATION_RATIO,
        TEST_RATIO,
        NOISE_LEVEL,
    )

    dataset_rebuilt = (
        not DATASET_DIR.exists()
        or not TRAIN_DIR.exists()
        or not VALIDATION_DIR.exists()
        or not TEST_DIR.exists()
        or not (DATASET_DIR / "etykiety.csv").exists()
        or combinations_rebuilt
        or noise_rebuilt
        or stage_changed(
            state,
            "dataset",
            dataset_parameters,
        )
    )

    if dataset_rebuilt:
        remove_directory(DATASET_DIR)
        create_dataset()

    state["dataset"] = repr(dataset_parameters)

    save_pipeline_state(state)