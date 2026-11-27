"""Проверить или восстановить исходные файлы лабораторных с контролем SHA256."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
from src.experiment import DATASETS

LAB = Path(__file__).resolve().parent
SOURCES = (
    (DATASETS["classification"],
     "https://raw.githubusercontent.com/dpidaparthi/loan-approval-classification/"
     "379a24f61cd5d9f032415b14a5797f30cf1d4a05/data/loan_data.csv"),
    (DATASETS["regression"],
     "https://data.mendeley.com/public-files/datasets/jmwb9ddd43/files/"
     "cc944ab8-d3c8-448c-ac1d-172e8cc7e11d/file_downloaded"),
)

for spec, url in SOURCES:
    path = LAB / "data" / "raw" / spec["file"]
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]:
        print(f"{path.name}: локальный файл соответствует SHA256")
        continue
    with urlopen(url, timeout=90) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError(f"SHA256 {path.name} не совпал; локальный файл не изменён")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    print(f"Сохранён {path}")
