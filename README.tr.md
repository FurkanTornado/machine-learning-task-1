# Machine Learning Task 1

[English](README.md) · Türkçe

Sınıflandırma, regresyon ve kümeleme uygulamaları.

## Klasörler

- `src/`: veri yükleme, ön işleme ve modeller.
- `datasets/`: eğitim, doğrulama ve test bölmeleri ile manifestler.
- `notebooks/`: üç analizin Jupyter defterleri.
- `results/`: metrikler, model çıktıları ve deney grafikleri.
- `images/`: okunabilir sonuç tabloları ve grafikler.
- `tests/`: veri ve ön işleme kontrolleri.

## Kurulum ve çalıştırma

Python 3.14 kullanın. Proje kökünde sanal ortamı oluşturun:

```sh
python -m venv .venv
```

Etkinleştirme: Windows PowerShell’de `.\.venv\Scripts\Activate.ps1`, macOS/Linux’ta `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python -m src.run_experiments
```

Paketler ve sürümleri [requirements.txt](requirements.txt) dosyasında. `run_experiments`, mevcut veri bölmelerini ve çıktıları doğrular. Deneyleri yeniden çalıştırmak için:

```sh
python -m src.classification
python -m src.regression
python -m src.clustering
```

Veri bölmelerini yeniden üretmek için `python prepare_datasets.py`; kontrolleri çalıştırmak için `python -m unittest discover -s tests`. Notebook'ları Jupyter üzerinden repo kökünden açın.

## Veri kaynağı

[Predict Students’ Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), Realinho, V., Vieira Martins, M., Machado, J. ve Baptista, L. (2021), UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5MC89) · Veri lisansı: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
