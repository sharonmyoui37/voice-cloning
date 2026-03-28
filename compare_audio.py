import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import tkinter as tk
from tkinter import filedialog


DEFAULT_SR = 16000
DEFAULT_SEARCH_DIR = Path("audio_output")
AUDIO_FILE_TYPES = [
    ("Audio files", "*.wav *.mp3 *.flac *.m4a *.ogg"),
    ("WAV files", "*.wav"),
    ("All files", "*.*"),
]

METRIC_NOTES = {
    "final_similarity": "Tong diem.",
    "mfcc_similarity": "Do giong phat am tong quat.",
    "mel_similarity": "Do giong pho nang luong.",
    "prosody_similarity": "Do giong nhip, pitch, cuong do.",
    "spectral_similarity": "Do giong mau am tong quat.",
    "contrast_similarity": "Do giong do tuong phan pho.",
    "centroid_similarity": "Do giong do sang/toi cua am.",
    "onset_rate_similarity": "Do giong nhip onset.",
}


def load_audio(path: Path, sr: int = DEFAULT_SR) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) == 0:
        raise ValueError(f"Audio rong sau khi trim: {path}")
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y.astype(np.float32)


def dtw_similarity(feat1: np.ndarray, feat2: np.ndarray) -> tuple[float, float, int]:
    distance, path = librosa.sequence.dtw(X=feat1, Y=feat2, metric="cosine")
    avg_cost = float(distance[-1, -1]) / max(len(path), 1)
    similarity = 1.0 / (1.0 + avg_cost)
    return similarity, avg_cost, len(path)


def finite_stats(values: np.ndarray) -> tuple[float, float] | None:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    return float(np.mean(values)), float(np.std(values))


def relative_stat_similarity(a: np.ndarray, b: np.ndarray) -> dict | None:
    stats_a = finite_stats(a)
    stats_b = finite_stats(b)
    if stats_a is None or stats_b is None:
        return None

    mean_a, std_a = stats_a
    mean_b, std_b = stats_b

    mean_similarity = 1.0 - abs(mean_a - mean_b) / (abs(mean_a) + abs(mean_b) + 1e-6)
    std_similarity = 1.0 - abs(std_a - std_b) / (abs(std_a) + abs(std_b) + 1e-6)

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "std_a": std_a,
        "std_b": std_b,
        "mean_similarity": max(0.0, mean_similarity),
        "std_similarity": max(0.0, std_similarity),
    }


def interpret_score(score: float) -> str:
    if score >= 0.85:
        return "Rat giong nhau ve mat am hoc/nghe giong."
    if score >= 0.70:
        return "Kha giong nhau, nhung van co khac biet de nhan ra."
    if score >= 0.50:
        return "Co mot so net giong, nhung khac biet kha ro."
    return "Khac nhau kha nhieu ve mat am hoc."


def compare_audio(path_a: Path, path_b: Path, sr: int = DEFAULT_SR) -> dict:
    y_a = load_audio(path_a, sr=sr)
    y_b = load_audio(path_b, sr=sr)

    mfcc_a = librosa.feature.mfcc(y=y_a, sr=sr, n_mfcc=13)
    mfcc_b = librosa.feature.mfcc(y=y_b, sr=sr, n_mfcc=13)

    mel_a = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y_a, sr=sr, n_mels=40),
        ref=np.max,
    )
    mel_b = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y_b, sr=sr, n_mels=40),
        ref=np.max,
    )

    contrast_a = librosa.feature.spectral_contrast(y=y_a, sr=sr)
    contrast_b = librosa.feature.spectral_contrast(y=y_b, sr=sr)

    centroid_a = librosa.feature.spectral_centroid(y=y_a, sr=sr)
    centroid_b = librosa.feature.spectral_centroid(y=y_b, sr=sr)

    mfcc_similarity, mfcc_cost, mfcc_path = dtw_similarity(mfcc_a, mfcc_b)
    mel_similarity, mel_cost, mel_path = dtw_similarity(mel_a, mel_b)
    contrast_similarity, contrast_cost, _ = dtw_similarity(contrast_a, contrast_b)
    centroid_similarity, centroid_cost, _ = dtw_similarity(centroid_a, centroid_b)

    pitch_a, _, _ = librosa.pyin(
        y_a,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    pitch_b, _, _ = librosa.pyin(
        y_b,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    pitch_stats = relative_stat_similarity(pitch_a, pitch_b)

    rms_a = librosa.feature.rms(y=y_a)[0]
    rms_b = librosa.feature.rms(y=y_b)[0]
    rms_stats = relative_stat_similarity(rms_a, rms_b)

    onsets_a = librosa.onset.onset_detect(y=y_a, sr=sr, units="time")
    onsets_b = librosa.onset.onset_detect(y=y_b, sr=sr, units="time")
    duration_a = len(y_a) / sr
    duration_b = len(y_b) / sr
    onset_rate_a = len(onsets_a) / max(duration_a, 1e-6)
    onset_rate_b = len(onsets_b) / max(duration_b, 1e-6)
    onset_rate_similarity = 1.0 - abs(onset_rate_a - onset_rate_b) / (
        abs(onset_rate_a) + abs(onset_rate_b) + 1e-6
    )
    onset_rate_similarity = max(0.0, onset_rate_similarity)

    prosody_parts = [onset_rate_similarity]
    if pitch_stats is not None:
        prosody_parts.extend(
            [pitch_stats["mean_similarity"], pitch_stats["std_similarity"]]
        )
    if rms_stats is not None:
        prosody_parts.extend([rms_stats["mean_similarity"], rms_stats["std_similarity"]])
    prosody_similarity = float(np.mean(prosody_parts))

    spectral_similarity = (contrast_similarity + centroid_similarity) / 2.0
    final_similarity = (
        0.4 * mfcc_similarity
        + 0.3 * mel_similarity
        + 0.2 * prosody_similarity
        + 0.1 * spectral_similarity
    )

    return {
        "english_file": str(path_a),
        "chinese_file": str(path_b),
        "sample_rate": sr,
        "duration_sec": {
            "english_file": round(duration_a, 3),
            "chinese_file": round(duration_b, 3),
        },
        "scores": {
            "final_similarity": round(final_similarity, 4),
            "mfcc_similarity": round(mfcc_similarity, 4),
            "mel_similarity": round(mel_similarity, 4),
            "prosody_similarity": round(prosody_similarity, 4),
            "spectral_similarity": round(spectral_similarity, 4),
            "contrast_similarity": round(contrast_similarity, 4),
            "centroid_similarity": round(centroid_similarity, 4),
            "onset_rate_similarity": round(onset_rate_similarity, 4),
        },
        "details": {
            "mfcc_dtw": {"avg_cost": round(mfcc_cost, 4), "path_length": mfcc_path},
            "mel_dtw": {"avg_cost": round(mel_cost, 4), "path_length": mel_path},
            "contrast_dtw": {"avg_cost": round(contrast_cost, 4)},
            "centroid_dtw": {"avg_cost": round(centroid_cost, 4)},
            "pitch": pitch_stats,
            "rms": rms_stats,
            "onset_rate_per_sec": {
                "english_file": round(onset_rate_a, 4),
                "chinese_file": round(onset_rate_b, 4),
            },
        },
        "interpretation": interpret_score(final_similarity),
    }


def find_audio_files(search_dir: Path) -> list[Path]:
    patterns = ("*.wav", "*.mp3", "*.flac", "*.m4a", "*.ogg")
    files = []
    for pattern in patterns:
        files.extend(search_dir.rglob(pattern))
    return sorted([path for path in files if path.is_file()])


def select_file_with_dialog(label: str, initial_dir: Path) -> Path | None:
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title=f"Chon file {label}",
            initialdir=str(initial_dir.resolve()),
            filetypes=AUDIO_FILE_TYPES,
        )
        root.destroy()
    except Exception:
        return None

    if not selected:
        return None
    return Path(selected)


def prompt_for_file(label: str, files: list[Path], exclude: Path | None = None) -> Path:
    if not files:
        raise FileNotFoundError("Khong tim thay file audio nao de chon.")

    available = [path for path in files if exclude is None or path != exclude]
    if not available:
        raise ValueError(f"Khong con file nao de chon cho {label}.")

    print(f"\nChon file {label}:")
    for index, path in enumerate(available, start=1):
        print(f"  {index}. {path}")

    while True:
        choice = input(f"Nhap so cho {label}: ").strip()
        if not choice.isdigit():
            print("Vui long nhap mot so hop le.")
            continue
        selected_index = int(choice)
        if 1 <= selected_index <= len(available):
            return available[selected_index - 1]
        print(f"Vui long chon so trong khoang 1 den {len(available)}.")


def resolve_input_file(
    given_path: Path | None,
    role_label: str,
    files: list[Path],
    search_dir: Path,
    exclude: Path | None = None,
) -> Path:
    if given_path is not None:
        if not given_path.exists():
            raise FileNotFoundError(f"Khong tim thay file cho {role_label}: {given_path}")
        return given_path

    selected = select_file_with_dialog(role_label, search_dir)
    if selected is not None:
        if exclude is not None and selected.resolve() == exclude.resolve():
            raise ValueError(f"File {role_label} trung voi file da chon truoc do.")
        return selected

    return prompt_for_file(role_label, files, exclude=exclude)


def print_human_report(result: dict, explain_metrics: bool) -> None:
    scores = result["scores"]
    durations = result["duration_sec"]
    details = result["details"]

    print(f"English file: {result['english_file']}")
    print(f"Chinese file: {result['chinese_file']}")
    print(
        "Duration (s): "
        f"EN={durations['english_file']} | ZH={durations['chinese_file']} | "
        f"SR={result['sample_rate']}"
    )
    print()

    ordered_metrics = [
        "final_similarity",
        "mfcc_similarity",
        "mel_similarity",
        "prosody_similarity",
        "spectral_similarity",
        "contrast_similarity",
        "centroid_similarity",
        "onset_rate_similarity",
    ]

    for metric_name in ordered_metrics:
        print(f"{metric_name:20}: {scores[metric_name]}")
        if explain_metrics:
            print(f"  note: {METRIC_NOTES[metric_name]}")

    print()

    pitch = details["pitch"]
    if pitch is not None:
        print(
            "Pitch mean/std (Hz): "
            f"EN={pitch['mean_a']:.2f}/{pitch['std_a']:.2f} | "
            f"ZH={pitch['mean_b']:.2f}/{pitch['std_b']:.2f}"
        )
        if explain_metrics:
            print(
                "  note: Mean pitch gan nhau thi cao do giong nhau hon. "
                "Std pitch phan anh muc do len xuong giong."
            )

    rms = details["rms"]
    if rms is not None:
        print(
            "RMS mean/std     : "
            f"EN={rms['mean_a']:.4f}/{rms['std_a']:.4f} | "
            f"ZH={rms['mean_b']:.4f}/{rms['std_b']:.4f}"
        )
        if explain_metrics:
            print(
                "  note: RMS lien quan den cuong do/nang luong. "
                "Gan nhau thi muc do manh nhe tong quat giong nhau hon."
            )

    onset_rates = details["onset_rate_per_sec"]
    print(
        "Onset rate (/s)  : "
        f"EN={onset_rates['english_file']} | ZH={onset_rates['chinese_file']}"
    )
    if explain_metrics:
        print(
            "  note: Onset rate la mot proxy cho toc do va nhip ngat khi noi, "
            "khong phai speech rate chuan."
        )

    print(f"\nInterpretation    : {result['interpretation']}")
    if explain_metrics:
        print(
            "Guide nhanh       : >0.85 rat giong | 0.70-0.85 kha giong | "
            "0.50-0.70 giong mot phan | <0.50 khac kha nhieu"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "So sanh 1 file tieng Anh va 1 file tieng Trung theo do tuong dong am hoc/"
            "nghe giong. Neu khong truyen duong dan, script se mo hop thoai chon file."
        )
    )
    parser.add_argument(
        "--english",
        type=Path,
        help="Duong dan file audio tieng Anh",
    )
    parser.add_argument(
        "--chinese",
        type=Path,
        help="Duong dan file audio tieng Trung",
    )
    parser.add_argument(
        "--search-dir",
        type=Path,
        default=DEFAULT_SEARCH_DIR,
        help="Thu muc de quet audio khi can chon file tuong tac",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=DEFAULT_SR,
        help="Sample rate dung de resample truoc khi tinh feature (mac dinh: 16000)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="In ket qua duoi dang JSON day du",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Them chu thich ngan cho tung metric",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    files = find_audio_files(args.search_dir)
    english_file = resolve_input_file(
        args.english,
        "tieng Anh",
        files,
        args.search_dir,
    )
    chinese_file = resolve_input_file(
        args.chinese,
        "tieng Trung",
        files,
        args.search_dir,
        exclude=english_file,
    )

    result = compare_audio(english_file, chinese_file, sr=args.sr)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print_human_report(result, explain_metrics=args.explain)


if __name__ == "__main__":
    main()
