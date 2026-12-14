"""Скачать обучающие данные соревнования Give Me Some Credit."""

import shutil
from pathlib import Path
from zipfile import ZipFile


PROJECT_DIR = Path(__file__).resolve().parents[1]
TARGET = PROJECT_DIR / "data/raw/cs-training.csv"


def download_training_csv(destination: Path = TARGET) -> Path:
    if destination.is_file():
        return destination

    import kagglehub

    try:
        # Данные конкурса сохраняются в локальном кеше KaggleHub.
        download_path = Path(kagglehub.competition_download("GiveMeSomeCredit"))
    except Exception as exc:
        raise RuntimeError(
            "Не удалось скачать данные Give Me Some Credit. Войдите в Kaggle через "
            "kagglehub.login(), примите правила конкурса на его странице и повторите запуск. "
            "Если CSV уже скачан, положите cs-training.csv в data/raw/."
        ) from exc

    if download_path.is_dir():
        candidates = sorted(download_path.rglob("cs-training.csv"))
        archives = sorted(download_path.rglob("*.zip"))
    elif download_path.is_file():
        candidates = [download_path] if download_path.name == "cs-training.csv" else []
        archives = [download_path] if download_path.suffix.lower() == ".zip" else []
    else:
        candidates, archives = [], []

    destination.parent.mkdir(parents=True, exist_ok=True)
    if candidates:
        shutil.copy2(candidates[0], destination)
        return destination

    for archive in archives:
        with ZipFile(archive) as source:
            matching = [name for name in source.namelist() if Path(name).name == "cs-training.csv"]
            if matching:
                # Из архива берём только нужный CSV, без распаковки остальных файлов.
                with source.open(matching[0]) as input_file, destination.open("wb") as output_file:
                    shutil.copyfileobj(input_file, output_file)
                return destination

    raise FileNotFoundError(f"В загруженных файлах не найден cs-training.csv: {download_path}")


if __name__ == "__main__":
    print(f"Обучающий CSV: {download_training_csv()}")
