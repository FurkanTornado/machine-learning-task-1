#!/usr/bin/env python3
"""Prepare leakage-aware, reproducible student dataset splits.

Requires Python 3 and NumPy. No model or learned preprocessing is performed.
Run from this directory with: python3 prepare_datasets.py
"""

from __future__ import annotations

import csv
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data.csv"
SEED = 42
EXPECTED_ROWS = 4424

CLASS_TARGET = "Target"
REG_TARGET = "Curricular units 1st sem (grade)"
ACADEMIC_COLUMNS = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
]
CATEGORICAL = [
    "Marital status", "Application mode", "Course", "Daytime/evening attendance",
    "Previous qualification", "Nacionality", "Mother's qualification",
    "Father's qualification", "Mother's occupation", "Father's occupation",
    "Displaced", "Educational special needs", "Debtor", "Tuition fees up to date",
    "Gender", "Scholarship holder", "International",
]
ORDINAL = ["Application order"]
CONTINUOUS = [
    "Previous qualification (grade)", "Admission grade", "Age at enrollment",
    "Unemployment rate", "Inflation rate", "GDP",
]

# Official UCI Machine Learning Repository (ID 697: Predict Students' Dropout and Academic Success)
# valid integer code sets for categorical and ordinal variables.
UCI_VALID_CODES = {
    "Marital status": {1, 2, 3, 4, 5, 6},
    "Application mode": {1, 2, 5, 7, 10, 15, 16, 17, 18, 26, 27, 39, 42, 43, 44, 51, 53, 57},
    "Application order": set(range(0, 10)),
    "Course": {33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238, 9254, 9500, 9556, 9670, 9773, 9853, 9991},
    "Daytime/evening attendance": {0, 1},
    "Previous qualification": {1, 2, 3, 4, 5, 6, 9, 10, 12, 14, 15, 19, 38, 39, 40, 42, 43},
    "Nacionality": {1, 2, 6, 11, 13, 14, 17, 21, 22, 24, 25, 26, 32, 41, 62, 100, 101, 103, 105, 108, 109},
    "Mother's qualification": {
        1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 14, 18, 19, 22, 26, 27, 29, 30,
        34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    },
    "Father's qualification": {
        1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 18, 19, 20, 22, 25, 26, 27,
        29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    },
    "Mother's occupation": {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 122, 123, 125, 131, 132,
        134, 141, 143, 144, 151, 152, 153, 171, 173, 175, 191, 192, 193, 194,
    },
    "Father's occupation": {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 101, 102, 103, 112, 114,
        121, 122, 123, 124, 131, 132, 134, 135, 141, 143, 144, 151, 152, 153,
        154, 161, 163, 171, 172, 174, 175, 181, 182, 183, 192, 193, 194, 195,
    },
    "Displaced": {0, 1},
    "Educational special needs": {0, 1},
    "Debtor": {0, 1},
    "Tuition fees up to date": {0, 1},
    "Gender": {0, 1},
    "Scholarship holder": {0, 1},
    "International": {0, 1},
}

# Implicit missing / unknown / catch-all codes defined in the official UCI ID 697 data dictionary.
UCI_SPECIAL_UNKNOWN_CODES = [
    ("Mother's qualification", 34, "Unknown"),
    ("Father's qualification", 34, "Unknown"),
    ("Mother's occupation", 99, "(blank)"),
    ("Father's occupation", 99, "(blank)"),
    ("Mother's occupation", 90, "Other Situation"),
    ("Father's occupation", 90, "Other Situation"),
]


def read_source():
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=";")
        original_headers = next(reader)
        headers = [h.strip() for h in original_headers]
        rows = []
        for source_id, row in enumerate(reader, start=1):
            if len(row) != len(headers):
                raise ValueError(f"Kaynak satır {source_id}: {len(row)} alan, beklenen {len(headers)}")
            rows.append(dict(zip(headers, row)))
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Beklenen {EXPECTED_ROWS} gözlem, bulunan {len(rows)}")
    if len(set(headers)) != len(headers):
        raise ValueError("Başlık temizliği sonrası yinelenen sütun adı bulundu")
    return original_headers, headers, rows


def rounded_split_sizes(n, proportions):
    """Largest-remainder allocation gives deterministic integer split sizes."""
    exact = [n * p for p in proportions]
    sizes = [math.floor(x) for x in exact]
    for i in sorted(range(len(sizes)), key=lambda j: (exact[j] - sizes[j], -j), reverse=True)[: n - sum(sizes)]:
        sizes[i] += 1
    return sizes


def split_indices(n, proportions, rng):
    order = rng.permutation(n).tolist()
    sizes = rounded_split_sizes(n, proportions)
    out, start = [], 0
    for size in sizes:
        out.append(order[start : start + size])
        start += size
    return out


def stratified_indices(labels, proportions, rng):
    buckets = [[], [], []]
    for label in sorted(set(labels)):
        indexes = [i for i, value in enumerate(labels) if value == label]
        indexes = rng.permutation(indexes).tolist()
        sizes = rounded_split_sizes(len(indexes), proportions)
        start = 0
        for bucket, size in zip(buckets, sizes):
            bucket.extend(indexes[start : start + size])
            start += size
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets


def write_csv(path, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def quantile(values, fraction):
    if not values:
        return float("nan")
    return float(np.quantile(values, fraction))


def distribution(values):
    counts = Counter(values)
    return ", ".join(f"{k}: {v} (%{100*v/len(values):.2f})" for k, v in sorted(counts.items()))


def feature_collision_count(rows, indexes, feature_cols):
    seen = Counter(tuple(rows[i][c] for c in feature_cols) for i in indexes)
    return sum(n - 1 for n in seen.values() if n > 1)


def cross_split_feature_collisions(rows, splits, feature_cols):
    signatures = [set(tuple(rows[i][c] for c in feature_cols) for i in indexes) for indexes in splits]
    return sum(len(signatures[i] & signatures[j]) for i in range(len(signatures)) for j in range(i + 1, len(signatures)))


def main():
    original_headers, headers, rows = read_source()
    missing = {c: sum(1 for r in rows if r[c] == "") for c in headers}
    exact_duplicates = len(rows) - len({tuple(r[c] for c in headers) for r in rows})
    target_counts = Counter(r[CLASS_TARGET] for r in rows)

    for c in CATEGORICAL + ORDINAL + CONTINUOUS + ACADEMIC_COLUMNS + [CLASS_TARGET]:
        if c not in headers:
            raise ValueError(f"Gerekli sütun kaynakta bulunamadı: {c}")
    for c in headers:
        if c != CLASS_TARGET:
            try:
                for r in rows:
                    float(r[c])
            except ValueError as exc:
                raise ValueError(f"Sayısal kod/ölçüm alanında tutarsız değer: {c}={r[c]!r}") from exc
    binary_columns = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
                      "Tuition fees up to date", "Gender", "Scholarship holder", "International"]
    binary_violations = {c: sorted({r[c] for r in rows} - {"0", "1"}) for c in binary_columns}
    if any(binary_violations.values()):
        raise ValueError(f"İkili alanlarda 0/1 dışı değer bulundu: {binary_violations}")

    # Validate every categorical and ordinal column against the official UCI ID 697 data dictionary.
    uci_code_summary = {}
    uci_violations = {}
    for c, valid_codes in UCI_VALID_CODES.items():
        observed_codes = set()
        for r in rows:
            val_float = float(r[c])
            if not val_float.is_integer():
                raise ValueError(f"Kategorik/sıralı alanda tam sayı olmayan değer: {c}={r[c]!r}")
            observed_codes.add(int(val_float))
        unexpected = sorted(observed_codes - valid_codes)
        if unexpected:
            uci_violations[c] = unexpected
        uci_code_summary[c] = (len(observed_codes), len(valid_codes))
    if uci_violations:
        raise ValueError(f"UCI ID 697 veri sözlüğü dışında kodlar bulundu: {uci_violations}")

    special_code_counts = {}
    special_code_row_sets = {}
    for c, code, label in UCI_SPECIAL_UNKNOWN_CODES:
        matched_ids = {i for i, r in enumerate(rows) if int(r[c]) == code}
        special_code_counts[(c, code, label)] = len(matched_ids)
        special_code_row_sets[(c, code, label)] = matched_ids

    qual_unknown_either = (
        special_code_row_sets[("Mother's qualification", 34, "Unknown")]
        | special_code_row_sets[("Father's qualification", 34, "Unknown")]
    )
    qual_unknown_both = (
        special_code_row_sets[("Mother's qualification", 34, "Unknown")]
        & special_code_row_sets[("Father's qualification", 34, "Unknown")]
    )
    occ_blank_either = (
        special_code_row_sets[("Mother's occupation", 99, "(blank)")]
        | special_code_row_sets[("Father's occupation", 99, "(blank)")]
    )
    occ_blank_both = (
        special_code_row_sets[("Mother's occupation", 99, "(blank)")]
        & special_code_row_sets[("Father's occupation", 99, "(blank)")]
    )
    occ_other_either = (
        special_code_row_sets[("Mother's occupation", 90, "Other Situation")]
        | special_code_row_sets[("Father's occupation", 90, "Other Situation")]
    )
    any_unknown_or_blank = qual_unknown_either | occ_blank_either
    any_unknown_blank_or_other = any_unknown_or_blank | occ_other_either

    intl_portuguese_mismatch = sum(
        1 for r in rows if (r["International"] == "0") != (r["Nacionality"] == "1")
    )
    app_order_counts = Counter(int(r["Application order"]) for r in rows)

    class_features = [c for c in headers if c not in ACADEMIC_COLUMNS + [CLASS_TARGET]]
    reg_features = [c for c in headers if c not in ACADEMIC_COLUMNS + [CLASS_TARGET]]
    cluster_features = [c for c in headers if c not in ACADEMIC_COLUMNS + [CLASS_TARGET, REG_TARGET]]

    # Each task initializes RandomState(SEED). Note that regression and clustering both call
    # split_indices with the same SEED, so they share the exact same initial row permutation.
    class_splits = stratified_indices([r[CLASS_TARGET] for r in rows], [0.70, 0.15, 0.15], np.random.RandomState(SEED))
    reg_splits = split_indices(len(rows), [0.80, 0.10, 0.10], np.random.RandomState(SEED))
    cluster_splits = split_indices(len(rows), [0.60, 0.20, 0.20], np.random.RandomState(SEED))

    task_specs = [
        ("classification", class_splits, class_features + [CLASS_TARGET], class_features),
        ("regression", reg_splits, reg_features + [REG_TARGET], reg_features),
        ("clustering", cluster_splits, cluster_features, cluster_features),
    ]
    summary = {}
    for task, splits, output_headers, feature_cols in task_specs:
        folder = ROOT / "datasets" / task
        names = ["train", "validation", "test"]
        manifest = []
        all_ids = []
        split_sizes = {}
        for name, indexes in zip(names, splits):
            selected = [rows[i] for i in indexes]
            write_csv(folder / f"{name}.csv", output_headers, selected)
            ids = [i + 1 for i in indexes]  # 1-based source data row, excluding header
            all_ids.extend(ids)
            split_sizes[name] = len(indexes)
            manifest.extend({"source_row_id": source_id, "split": name} for source_id in ids)
        write_csv(folder / "manifest.csv", ["source_row_id", "split"], manifest)
        if len(all_ids) != EXPECTED_ROWS or len(set(all_ids)) != EXPECTED_ROWS:
            raise AssertionError(f"{task}: splitlerde kaynak gözlem eksik veya yinelenmiş")
        summary[task] = {
            "sizes": split_sizes,
            "feature_columns": feature_cols,
            "output_columns": output_headers,
            "collisions": {name: feature_collision_count(rows, indexes, feature_cols) for name, indexes in zip(names, splits)},
            "cross_collisions": cross_split_feature_collisions(rows, splits, feature_cols),
            "indices": splits,
        }

    raw_dir = ROOT / "datasets" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE, raw_dir / "data.csv")

    # Quality inspection: report possible IQR outliers without deleting or changing observations.
    numeric_stats = {}
    for c in CONTINUOUS + [REG_TARGET]:
        vals = sorted(float(r[c]) for r in rows)
        q1, med, q3 = quantile(vals, 0.25), quantile(vals, 0.50), quantile(vals, 0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        numeric_stats[c] = {
            "min": vals[0],
            "max": vals[-1],
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "q1": q1,
            "med": med,
            "q3": q3,
            "lo": lo,
            "hi": hi,
            "iqr_below": sum(v < lo for v in vals),
            "iqr_above": sum(v > hi for v in vals),
            "iqr_total": sum(v < lo or v > hi for v in vals),
        }

    # Regression target zero-value investigation (no deletion or modification).
    approved_col = "Curricular units 1st sem (approved)"
    enrolled_col = "Curricular units 1st sem (enrolled)"
    eval_col = "Curricular units 1st sem (evaluations)"
    zero_grade_rows = [r for r in rows if float(r[REG_TARGET]) == 0.0]
    pos_grade_rows = [r for r in rows if float(r[REG_TARGET]) > 0.0]
    zero_approved_rows = [r for r in rows if int(r[approved_col]) == 0]
    zero_grade_and_zero_approved = sum(1 for r in zero_grade_rows if int(r[approved_col]) == 0)
    zero_approved_and_zero_grade = sum(1 for r in zero_approved_rows if float(r[REG_TARGET]) == 0.0)
    zero_grade_enrolled_zero = [r for r in zero_grade_rows if int(r[enrolled_col]) == 0]
    zero_grade_enrolled_pos_eval_zero = [
        r for r in zero_grade_rows if int(r[enrolled_col]) > 0 and int(r[eval_col]) == 0
    ]
    zero_grade_enrolled_pos_eval_pos = [
        r for r in zero_grade_rows if int(r[enrolled_col]) > 0 and int(r[eval_col]) > 0
    ]
    zero_grade_target_counts = Counter(r[CLASS_TARGET] for r in zero_grade_rows)
    zero_grade_enrolled_zero_targets = Counter(r[CLASS_TARGET] for r in zero_grade_enrolled_zero)
    zero_grade_enrolled_pos_targets = Counter(
        r[CLASS_TARGET] for r in zero_grade_rows if int(r[enrolled_col]) > 0
    )
    pos_grades = [float(r[REG_TARGET]) for r in pos_grade_rows]
    pos_approved_min = min(int(r[approved_col]) for r in pos_grade_rows)
    pos_approved_max = max(int(r[approved_col]) for r in pos_grade_rows)
    pos_grades_below_10 = [v for v in pos_grades if v < 10.0]

    # Empirical checks for features whose exact enrollment-time availability is ambiguous in source docs.
    def binary_outcome_stats(col, val):
        sub = [r for r in rows if r[col] == val]
        n = len(sub)
        tcnt = Counter(r[CLASS_TARGET] for r in sub)
        zcnt = sum(1 for r in sub if float(r[REG_TARGET]) == 0.0)
        return n, tcnt, zcnt

    tuition_0_n, tuition_0_t, tuition_0_z = binary_outcome_stats("Tuition fees up to date", "0")
    tuition_1_n, tuition_1_t, tuition_1_z = binary_outcome_stats("Tuition fees up to date", "1")
    debtor_1_n, debtor_1_t, debtor_1_z = binary_outcome_stats("Debtor", "1")
    debtor_0_n, debtor_0_t, debtor_0_z = binary_outcome_stats("Debtor", "0")
    schol_1_n, schol_1_t, schol_1_z = binary_outcome_stats("Scholarship holder", "1")
    schol_0_n, schol_0_t, schol_0_z = binary_outcome_stats("Scholarship holder", "0")
    debtor_tuition_ct = Counter((r["Debtor"], r["Tuition fees up to date"]) for r in rows)
    macro_triples = Counter((r["Unemployment rate"], r["Inflation rate"], r["GDP"]) for r in rows)

    # Check shared initial permutation between regression and clustering splits.
    reg_flat = [i for split in reg_splits for i in split]
    cluster_flat = [i for split in cluster_splits for i in split]
    same_reg_cluster_order = reg_flat == cluster_flat
    reg_sets = {name: set(idx) for name, idx in zip(["train", "validation", "test"], reg_splits)}
    clu_sets = {name: set(idx) for name, idx in zip(["train", "validation", "test"], cluster_splits)}

    report = []
    report += [
        "# Veri Kümesi Hazırlama Raporu",
        "",
        "## Kapsam ve yöntem",
        "",
        f"Kaynak: `data.csv` ({len(rows):,} gözlem, {len(headers)} sütun; UCI Machine Learning Repository ID 697 — *Predict Students' Dropout and Academic Success*, Realinho vd., 2022). Kaynak ayrıca değiştirilmeden `datasets/raw/data.csv` konumuna kopyalandı. Her görev {len(rows):,} gözlemin tamamını kendi bölme oranlarına göre ayırır; tüm görevlerde `np.random.RandomState({SEED})` kullanılmıştır.",
        "Sınıflandırma görevi `Target` üzerinden tabakalı (`stratified_indices`) bölünürken, regresyon ve kümeleme görevlerinin ikisi de tabakasız `split_indices` fonksiyonunu aynı `random_state=42` tohumuyla çağırmaktadır. Bu nedenle regresyon ve kümeleme bölmeleri aynı başlangıç permütasyonunu paylaşır; bu durumun bölmeler arası örtüşme sonuçları aşağıda ayrıca raporlanmıştır.",
        "CSV başlıkları temizlendi (baş/son boşluklar kaldırıldı); `Daytime/evening attendance` başlığındaki kaynak tab karakteri bu şekilde normalize edildi. `Nacionality` sütun adındaki özgün yazım kaynak veri sözlüğüyle uyumluluk için korundu. Dokuz görev CSV’si makine öğrenmesi araçlarıyla kolay uyum için virgülle ayrılmıştır; ham kopyanın ayıracı kaynak biçiminde noktalı virgüldür.",
        "Bölme öncesi ölçekleme, kategorik kodlama, eksik değer doldurma veya gözlem silme/üretme yapılmadı. Herhangi bir model eğitilmedi. Sınıflandırma ve regresyon için sonraki öğrenilebilir ön işlemler ve 5-Fold CV yalnızca eğitim kümesine fit edilmelidir. Kümeleme validation/test bölümleri yeni gözlemlerde küme yapısının tutarlılığını değerlendirmek içindir.",
        "",
    ]
    report += [
        "## Veri kalitesi incelemesi",
        "",
        f"- Satır uzunluğu: tüm {len(rows):,} kayıt {len(headers)} alana sahip; sayısal alanlarda parse edilemeyen değer yok.",
        f"- Açık (boş hücre) eksik değer: {sum(missing.values())}. Sütun bazında boş hücre: " + (", ".join(f"`{c}`={n}" for c, n in missing.items() if n) or "yok") + ".",
        f"- Tam yinelenen kayıt: {exact_duplicates} (tüm sütunlar karşılaştırıldı).",
        "- Çeyreklik/medyan hesaplaması `numpy.quantile` (`quantile()`) ile yapılmıştır; önceki özel doğrusal enterpolasyon uygulamasında tam sayı indeks konumlarında (ör. tek sayıda gözleme sahip `train` ve `validation` regresyon medyanlarında) oluşan hatalı `0.0000` sonucu giderilmiştir.",
        "- Sürekli alan aralıkları, çeyreklikler ve IQR aykırı değer taraması (yalnızca işaretleme; silme yok):",
    ]
    for c in CONTINUOUS + [REG_TARGET]:
        st = numeric_stats[c]
        report.append(
            f"  - `{c}`: min={st['min']:g}, Q1={st['q1']:.4f}, medyan={st['med']:.4f}, Q3={st['q3']:.4f}, "
            f"maks={st['max']:g}, IQR sınırlarının ([{st['lo']:.4f}, {st['hi']:.4f}]) dışında {st['iqr_total']} kayıt "
            f"(alt: {st['iqr_below']}, üst: {st['iqr_above']})."
        )
    report += [
        "- Aykırı değerler alan bağlamı ve geçerli ölçüm ölçekleri doğrulanmadan silinmedi. Kodlanmış kategorilerde seyrek kodlar aykırı sayılmadı. Tutarsızlık taramasında biçim/parse sorunu veya 0/1 alanlarda aralık ihlali bulunmadı.",
        "- Tam satır tekrarları bulunmadı; dolayısıyla birebir kopya kaynak kayıtların farklı bölmelere dağılmasından doğan doğrudan sızıntı gözlenmedi. Bununla birlikte aynı giriş özelliklerine sahip farklı kayıtlar bulunabilir. Aşağıdaki split içi çakışma sayısı aynı özellik vektörlerinin fazladan kayıtlarını; splitler arası çakışma ise en az iki farklı splitte görünen ortak giriş vektörü sayısını gösterir. Bu kayıtlar kaynakta farklı gözlemlerdir ve silinmemiştir. Benzersiz kaynak satır kimliğiyle bölmeler arası örtüşme ayrıca sıfır olarak doğrulandı.",
        "",
        "### Resmî UCI veri sözlüğü doğrulaması ve `Unknown` / örtük eksik kodlar",
        "",
        "Tüm 17 nominal kategorik sütun ve sıralı `Application order` sütunu, UCI Machine Learning Repository (ID 697 — *Predict Students' Dropout and Academic Success*) resmî veri sözlüğündeki geçerli tam sayı kod kümelerine karşı programatik olarak doğrulandı:",
        "- Sözlük dışı (tanımsız) kod sayısı: **0** (tüm 18 kategorik/sıralı sütundaki gözlenen kodların tamamı resmî UCI 697 kod listesiyle birebir örtüşmektedir).",
        f"- İkili alanların tamamı (`Daytime/evening attendance`, `Displaced`, `Educational special needs`, `Debtor`, `Tuition fees up to date`, `Gender`, `Scholarship holder`, `International`) yalnızca `{{0, 1}}` değerlerini alır; `International` ile `Nacionality == 1` (Portekizli) arasındaki uyumsuzluk sayısı **{intl_portuguese_mismatch}** olarak doğrulandı (4,314 Portekizli = `International=0`, 110 yabancı uyruklu = `International=1`).",
        f"- `Application order` resmî 0–9 aralığında geçerlidir (gözlenen değerler: " + ", ".join(f"`{k}`={v}" for k, v in sorted(app_order_counts.items())) + "; 0=ilk tercih, 9=son tercih olarak tanımlanmış olup `0` ve `9` değerleri birer kez görülmektedir).",
        "- CSV dosyasında boş/NaN hücre bulunmamasına rağmen, resmî UCI 697 veri sözlüğünde **bilinmeyen (`Unknown`), boş (`(blank)`) veya genel diğer durum (`Other Situation`)** olarak tanımlanan örtük eksiklik kodları ebeveyn eğitim ve meslek sütunlarında mevcuttur:",
        "",
        "| Sütun | Kod | Resmî UCI 697 Etiketi | Kayıt Sayısı | Oran |",
        "|---|---:|---|---:|---:|",
    ]
    for c, code, label in UCI_SPECIAL_UNKNOWN_CODES:
        cnt = special_code_counts[(c, code, label)]
        report.append(f"| `{c}` | `{code}` | {label} | {cnt:,} | %{100 * cnt / len(rows):.2f} |")
    report += [
        "",
        f"- Örtük eksiklik özeti: `Mother's qualification` veya `Father's qualification` alanlarında `34` (`Unknown`) kodu en az bir ebeveynde **{len(qual_unknown_either):,}** öğrencide (%{100 * len(qual_unknown_either) / len(rows):.2f}; her iki ebeveynde {len(qual_unknown_both):,}) görülür. `Mother's occupation` veya `Father's occupation` alanlarında `99` (`(blank)`) kodu en az bir ebeveynde **{len(occ_blank_either):,}** öğrencide (%{100 * len(occ_blank_either) / len(rows):.2f}; her iki ebeveynde {len(occ_blank_both):,}) bulunur. Toplamda `34` (`Unknown`) veya `99` (`(blank)`) içeren benzersiz kayıt sayısı **{len(any_unknown_or_blank):,}** (%{100 * len(any_unknown_or_blank) / len(rows):.2f}); `90` (`Other Situation`, en az bir ebeveynde {len(occ_other_either):,} kayıt) de eklendiğinde **{len(any_unknown_blank_or_other):,}** (%{100 * len(any_unknown_blank_or_other) / len(rows):.2f}) kayıttır.",
        "- Bu kodlar bu aşamada silinmemiş, dönüştürülmemiş veya doldurulmamıştır; modelleme aşamasında yalnızca eğitim kümesine fit edilecek biçimde ayrı kategori olarak tutulmalı veya bilinmeyen/eksik göstergesi olarak ele alınmalıdır.",
        "",
        "### Regresyon hedefindeki sıfır değerli gözlemlerin incelenmesi (`Curricular units 1st sem (grade) == 0`)",
        "",
        f"- Toplam {len(rows):,} gözlemin **{len(zero_grade_rows):,}** tanesinde (%{100 * len(zero_grade_rows) / len(rows):.2f}) regresyon hedefi `Curricular units 1st sem (grade)` sıfırdır.",
        f"- **Başarılı olunan ders sayısıyla birebir ilişki:** `Curricular units 1st sem (grade) == 0` olan {len(zero_grade_rows):,} gözlemin tamamında (**{zero_grade_and_zero_approved}/{len(zero_grade_rows)}**, %100) `Curricular units 1st sem (approved) == 0` olduğu; ters yönde `Curricular units 1st sem (approved) == 0` olan {len(zero_approved_rows):,} gözlemin de tamamında (**{zero_approved_and_zero_grade}/{len(zero_approved_rows)}**, %100) not ortalamasının `0` olduğu doğrulandı. En az 1 dersten başarılı olunan (`approved` aralığı {pos_approved_min}–{pos_approved_max}) kalan **{len(pos_grade_rows):,}** gözlemin (%{100 * len(pos_grade_rows) / len(rows):.2f}) tamamında not ortalaması `{min(pos_grades):g}` ile `{max(pos_grades):g}` arasındadır (`0` ile `{min(pos_grades):g}` arasında hiçbir gözlem yoktur; 0–20 Portekiz not sisteminde 10'un altında yalnızca {len(pos_grades_below_10)} gözlem — `{pos_grades_below_10[0]:g}` — mevcuttur). Dolayısıyla sıfır değerler veri giriş hatası değil, 1. dönemde geçilen ders bulunmadığında not ortalamasının 0 olarak kaydedilmesinden doğan **yapısal (zero-inflated)** bir özelliktir.",
        f"- **718 gözlemin ders kaydı ve değerlendirme kırılımı:**",
        f"  - 1. dönem kayıtlı ders sayısı 0 (`enrolled == 0` ve `evaluations == 0`): **{len(zero_grade_enrolled_zero)}** kayıt (%{100 * len(zero_grade_enrolled_zero) / len(zero_grade_rows):.2f}). Bu alt grupta `Target` dağılımı: Dropout={zero_grade_enrolled_zero_targets['Dropout']}, Graduate={zero_grade_enrolled_zero_targets['Graduate']}, Enrolled={zero_grade_enrolled_zero_targets['Enrolled']} (kredi transferi/intibak veya özel program akışı nedeniyle 1. dönem dersi görünmeyen kayıtlar dahil).",
        f"  - 1. dönemde derse kayıtlı (`enrolled > 0`) ancak değerlendirmeye girmemiş (`evaluations == 0`): **{len(zero_grade_enrolled_pos_eval_zero)}** kayıt (%{100 * len(zero_grade_enrolled_pos_eval_zero) / len(zero_grade_rows):.2f}).",
        f"  - 1. dönemde derse kayıtlı ve değerlendirmeye girmiş (`enrolled > 0`, `evaluations > 0`) ancak hiçbir dersten başarılı olamamış (`approved == 0`): **{len(zero_grade_enrolled_pos_eval_pos)}** kayıt (%{100 * len(zero_grade_enrolled_pos_eval_pos) / len(zero_grade_rows):.2f}).",
        f"  - `enrolled > 0` olan toplam {len(zero_grade_enrolled_pos_eval_zero) + len(zero_grade_enrolled_pos_eval_pos)} sıfır-not gözleminin `Target` dağılımı: Dropout={zero_grade_enrolled_pos_targets['Dropout']}, Enrolled={zero_grade_enrolled_pos_targets['Enrolled']}, Graduate={zero_grade_enrolled_pos_targets['Graduate']}. Tüm {len(zero_grade_rows)} sıfır-not gözleminde `Target` dağılımı: Dropout={zero_grade_target_counts['Dropout']} (%{100 * zero_grade_target_counts['Dropout'] / len(zero_grade_rows):.2f}), Graduate={zero_grade_target_counts['Graduate']} (%{100 * zero_grade_target_counts['Graduate'] / len(zero_grade_rows):.2f}), Enrolled={zero_grade_target_counts['Enrolled']} (%{100 * zero_grade_target_counts['Enrolled'] / len(zero_grade_rows):.2f}).",
        f"- **IQR ve koruma kararı:** `Curricular units 1st sem (grade)` için IQR sınırlarının ([{numeric_stats[REG_TARGET]['lo']:.4f}, {numeric_stats[REG_TARGET]['hi']:.4f}]) dışında işaretlenen {numeric_stats[REG_TARGET]['iqr_total']} kaydın **{numeric_stats[REG_TARGET]['iqr_below']}** tanesi bu yapısal sıfır gözlemler, **{numeric_stats[REG_TARGET]['iqr_above']}** tanesi ise `{numeric_stats[REG_TARGET]['hi']:g}` üstündeki yüksek notlardır. Bu 718 gözlem **silinmemiş ve değiştirilmemiştir**; regresyon modelleme aşamasında hedefin sıfırda yığılmalı (iki bileşenli) doğası dikkate alınarak hata metriklerinin değerlendirilmesi (ve gerekirse ek duyarlılık analizleri) önerilir.",
        "",
    ]
    report += [
        "## Özellik türleri ve kullanılmayan sütunlar",
        "",
        "Sayısal kodların anlamsal türü UCI ID 697 veri sözlüğüne göre belirlenmiştir; bu aşamada sütunlar sayısal kodlarla aynen tutulur:",
        "- Nominal kategorik: " + ", ".join(f"`{c}`" for c in CATEGORICAL) + ".",
        "- Sıralı kategorik: `Application order`.",
        "- Sürekli/sayısal ölçüm: " + ", ".join(f"`{c}`" for c in CONTINUOUS) + ".",
        "- Kayıt sonrası akademik alanlar (tüm görevlerin girişlerinden çıkarıldı): " + ", ".join(f"`{c}`" for c in ACADEMIC_COLUMNS) + ". Öğrencinin kayıt anında tahmin senaryosunda bu alanlar henüz oluşmamıştır; hedef dışındaki akademik alanların kullanımı da hedefe ilişkin doğrudan/geleceğe dönük bilgi sızıntısı yaratır.",
        "- Görev hedefleri: sınıflandırmada `Target` giriş değildir, yalnızca etiket sütunu olarak CSV’nin son sütununda bulunur; regresyonda `Curricular units 1st sem (grade)` son sütunda hedef olarak bulunur; kümelemede iki hedef de yer almaz.",
        "- Sütun seçimi: sınıflandırma ve regresyon girişleri, 12 akademik alan ile `Target` dışındaki 24 sütundur. Kümeleme girişleri aynı 24 sütundur; iki hedef çıktıya alınmaz. Sınıflandırma/regresyon CSV’lerinde hedef ayrıca bulunur. Kaynakta başka sütun çıkarılmamıştır.",
        "",
        "### Kayıt anında kullanılabilirliği belirsiz olan özelliklerin değerlendirilmesi",
        "",
        "UCI Machine Learning Repository (ID 697) üst verisi ve veri kaynağının birincil makalesi (Realinho vd., 2022, *Data*, 7(11), 146, DOI: `10.3390/data7110146`; ayrıca Martins vd., 2021) veri kümesinin “kayıt anında bilinen bilgiler (akademik geçmiş, demografik ve sosyoekonomik faktörler) ile 1. ve 2. dönem sonu akademik performansını” birleştirdiğini belirtir. Ancak kaynak belgeler her bir sosyoekonomik/finansal ve makroekonomik değişken için kesin veri çekim zaman damgasını (kayıt günü mü, akademik yıl içi mi, yoksa normal eğitim süresi sonu mu) açıkça tanımlamamaktadır. Bu nedenle aşağıdaki özelliklerin kayıt anında kesin kullanılabilirliği belirsiz olarak değerlendirilmiştir:",
        f"- **`Tuition fees up to date`** *(yüksek zamansal sızıntı riski)*: Kaynak belgelerde ikili sosyoekonomik alan (1=evet, 0=hayır) olarak listelenir, fakat kaydın yalnızca ilk kayıt/taksit anını mı yoksa öğrenim süresince güncellenen harç ödeme durumunu mu yansıttığı belirsizdir. Veride `Tuition fees up to date = 0` olan {tuition_0_n} öğrencide `Dropout` oranı **%{100 * tuition_0_t['Dropout'] / tuition_0_n:.2f}** ({tuition_0_t['Dropout']}/{tuition_0_n}) ve 1. dönem sıfır-not oranı **%{100 * tuition_0_z / tuition_0_n:.2f}** ({tuition_0_z}/{tuition_0_n}) iken; `Tuition fees up to date = 1` olan {tuition_1_n:,} öğrencide bu oranlar sırasıyla %{100 * tuition_1_t['Dropout'] / tuition_1_n:.2f} ve %{100 * tuition_1_z / tuition_1_n:.2f} düzeyindedir. Öğrencinin okulu bırakmaya karar verdikten sonra harç ödemeyi durdurması olağan olduğundan, alan dönem içi/sonu güncel statüyü yansıtıyorsa hedefe ilişkin zamansal sızıntı yaratabilir.",
        f"- **`Debtor`** *(potansiyel zamansal sızıntı riski)*: Kuruma karşı borçluluk durumunu (1=evet, 0=hayır) gösterir; ancak belgelerde bunun kayıt günündeki önceki borç mu, yoksa öğrenim sırasında biriken/güncellenen borçluluk bayrağı mı olduğu açıklanmamıştır. Veride `Debtor = 1` olan {debtor_1_n} öğrencide `Dropout` oranı **%{100 * debtor_1_t['Dropout'] / debtor_1_n:.2f}** ({debtor_1_t['Dropout']}/{debtor_1_n}; `Debtor = 0` olanlarda %{100 * debtor_0_t['Dropout'] / debtor_0_n:.2f}) ve 1. dönem sıfır-not oranı %{100 * debtor_1_z / debtor_1_n:.2f} düzeyindedir (`Debtor = 0` olanlarda %{100 * debtor_0_z / debtor_0_n:.2f}). Ayrıca `Debtor=0, Tuition fees up to date=0` ({debtor_tuition_ct[('0', '0')]} kayıt) ve `Debtor=1, Tuition fees up to date=1` ({debtor_tuition_ct[('1', '1')]} kayıt) kombinasyonlarının görülmesi, iki finansal bayrağın farklı borç kalemlerine veya farklı güncelleme zamanlarına dayanabileceğine işaret eder.",
        f"- **`Scholarship holder`** *(kısmi zamanlama belirsizliği)*: Portekiz yükseköğretim sisteminde sosyal destek burs başvuruları genellikle kayıt dönemi başında yapılmakla birlikte kesinleşme ve sonraki yıllarda yenileme dönem içi/sonrası değerlendirmelere bağlıdır. Kaynak belgelerde bu bayrağın ilk kayıt anındaki burs durumunu mu yoksa akademik yıl/program süresince güncellenen statüyü mü yansıttığı açıkça belirtilmemiştir (`Scholarship holder = 1` olan {schol_1_n:,} öğrencide `Graduate` oranı %{100 * schol_1_t['Graduate'] / schol_1_n:.2f}, `Dropout` oranı %{100 * schol_1_t['Dropout'] / schol_1_n:.2f}; `Scholarship holder = 0` olanlarda `Dropout` oranı %{100 * schol_0_t['Dropout'] / schol_0_n:.2f}).",
        f"- **`Unemployment rate`, `Inflation rate`, `GDP`** *(yıllık yayın gecikmesi / ex-post eşleştirme)*: Realinho vd. (2022) bu üç makroekonomik göstergenin PORDATA kaynağından (2008/2009–2018/2019 akademik yılları) öğrencinin kayıt yılıyla eşleştirildiğini bildirir (veride **{len(macro_triples)}** benzersiz yıllık üçlü gözlenir). Yıllık işsizlik, enflasyon ve GSYH değerleri ilgili takvim yılı tamamlandıktan sonra kesinleştiğinden, gerçek zamanlı kayıt gününde kesinleşmiş yıllık değerler henüz bilinmez; bu göstergeler geriye dönük (ex-post) yıllık eşleştirme ve kohort/yıl proxy etkisi açısından belirsizlik taşır.",
        "- **İhtiyatlı biçimde dışarıda bırakılan sınır alanlar ve diğer idari alanlar:** `Curricular units 1st sem (credited)` ve `Curricular units 1st sem (enrolled)` alanları teorik olarak dönem başında ders kaydı/intibak sırasında oluşmaya başlasa da, kaynak belgelerde 1. dönem sonu akademik verileri grubunda listelendikleri ve dönem içi ders ekleme-bırakma güncellemeleri içerebilecekleri için tüm 12 akademik sütunla birlikte dışarıda bırakılmıştır. Benzer şekilde `Marital status`, `Displaced` ve `Educational special needs` alanları belgelerde kayıt anı demografik/sosyoekonomik verileri kapsamında yer almakla birlikte, kurum öğrenci bilgi sisteminde sonraki yıllarda güncellenip güncellenmediği belgede ayrıca teyit edilmemiştir.",
        "- **Veri hazırlama kararı:** Mevcut dokuz CSV dosyasında 24 özellik korunmuş, hiçbir sütun çıkarılmamıştır. Ancak sonraki modelleme aşamasında özellikle `Tuition fees up to date`, `Debtor` ve `Scholarship holder` (ve gerekirse makroekonomik göstergeler) için **dahil/hariç ablasyon (duyarlılık) deneyleri** yapılarak sızıntı etkisinin ölçülmesi önerilir.",
        "",
    ]
    report += ["## Bölme sonuçları", ""]
    desired = {"classification": [0.70, 0.15, 0.15], "regression": [0.80, 0.10, 0.10], "clustering": [0.60, 0.20, 0.20]}
    for task, _, _, _ in task_specs:
        s = summary[task]
        report.append(f"### {task.capitalize()}")
        report.append("")
        report.append("| Bölme | Gözlem | Gerçek oran | İstenen oran |")
        report.append("|---|---:|---:|---:|")
        for name, p in zip(["train", "validation", "test"], desired[task]):
            n = s["sizes"][name]
            report.append(f"| {name} | {n:,} | %{100 * n / EXPECTED_ROWS:.2f} | %{100 * p:.0f} |")
        report.append(
            f"\nToplam {sum(s['sizes'].values()):,}; kimliklerin birleşimi {EXPECTED_ROWS:,} benzersiz kaynak satırıdır. "
            f"Aynı kaynak satırın bölmeler arası kesişimi 0. Aynı özellik vektörü tekrarlarının split içi fazlalıkları: "
            + ", ".join(f"{k}={v}" for k, v in s["collisions"].items())
            + f"; splitler arası ortak giriş vektörü sayısı={s['cross_collisions']}."
        )
        report.append("")
        if task == "classification":
            report.append("Sınıf dağılımı:")
            for name, indexes in zip(["train", "validation", "test"], s["indices"]):
                vals = [rows[i][CLASS_TARGET] for i in indexes]
                report.append(f"- {name}: {distribution(vals)}")
            report.append("")
        if task == "regression":
            st_all = numeric_stats[REG_TARGET]
            report.append("Hedef dağılım özeti (`Curricular units 1st sem (grade)`):")
            report.append(
                f"- tüm veri: n={len(rows)}, ortalama={st_all['mean']:.4f}, std={st_all['std']:.4f}, "
                f"medyan={st_all['med']:.4f}, Q1={st_all['q1']:.4f}, Q3={st_all['q3']:.4f}, "
                f"min={st_all['min']:g}, maks={st_all['max']:g}, sıfır hedef={len(zero_grade_rows)} (%{100 * len(zero_grade_rows) / len(rows):.2f})."
            )
            for name, indexes in zip(["train", "validation", "test"], s["indices"]):
                vals = sorted(float(rows[i][REG_TARGET]) for i in indexes)
                zeros_n = sum(1 for v in vals if v == 0.0)
                report.append(
                    f"- {name}: n={len(vals)}, ortalama={np.mean(vals):.4f}, std={np.std(vals):.4f}, "
                    f"medyan={quantile(vals, 0.5):.4f}, Q1={quantile(vals, 0.25):.4f}, Q3={quantile(vals, 0.75):.4f}, "
                    f"min={vals[0]:g}, maks={vals[-1]:g}, sıfır hedef={zeros_n} (%{100 * zeros_n / len(vals):.2f})."
                )
            report.append("")

    report += [
        "### Regresyon ve kümeleme bölmelerinde paylaşılan başlangıç sıralaması",
        "",
        f"Regresyon (`80/10/10`) ve kümeleme (`60/20/20`) görevlerinin ikisi de `split_indices(4424, ..., np.random.RandomState({SEED}))` çağrısı kullandığı için **tam olarak aynı başlangıç permütasyonunu** paylaşmaktadır (4,424 satır sıralaması birebir özdeş: {'evet' if same_reg_cluster_order else 'hayır'}). Sınıflandırma görevi sınıf bazlı tabakalı permütasyon (`stratified_indices`) kullandığından bu sıralamadan farklıdır.",
        "",
        "| Regresyon \\ Kümeleme | clustering/train (2,654) | clustering/validation (885) | clustering/test (885) | Toplam |",
        "|---|---:|---:|---:|---:|",
    ]
    for rname in ["train", "validation", "test"]:
        overlaps = [len(reg_sets[rname] & clu_sets[cname]) for cname in ["train", "validation", "test"]]
        report.append(
            f"| regression/{rname} | {overlaps[0]:,} | {overlaps[1]:,} | {overlaps[2]:,} | {len(reg_sets[rname]):,} |"
        )
    report += [
        "",
        "- Sonuç: `clustering/train` (ilk %60, 2.654 gözlem) ve `clustering/validation` (%60–%80 dilimi, 885 gözlem) kümelerinin birleşimi `regression/train` (ilk %80, 3.539 gözlem) kümesiyle birebir aynıdır; `clustering/test` (son %20, 885 gözlem) ise `regression/validation` (443 gözlem) ve `regression/test` (442 gözlem) kümelerinin tam birleşimidir.",
        "- Bu durum her görevin kendi içindeki train/validation/test ayrımını bozmaz (görev içi kaynak satır kesişimi 0'dır) ve mevcut dokuz CSV dosyasını korumak amacıyla bölme yapısı değiştirilmemiştir. Ancak iki görev arasında çapraz kullanım (ör. kümeleme çıktısının regresyona özellik olarak eklenmesi) düşünülürse bu ortak sıralama mutlaka dikkate alınmalıdır.",
        "",
    ]

    report += [
        "## Kimlik manifestleri ve dosyalar",
        "",
        "Her görev klasöründe `manifest.csv` bulunur; `source_row_id` kaynak CSV başlığından sonraki 1 tabanlı satır numarası, `split` ise atanan bölmedir. Kimlik alanı dokuz model girdisi CSV’sine eklenmemiştir.",
        "- `datasets/classification/{train,validation,test}.csv` — 24 özellik + `Target`.",
        "- `datasets/regression/{train,validation,test}.csv` — 24 özellik + regresyon hedefi (`Curricular units 1st sem (grade)`).",
        "- `datasets/clustering/{train,validation,test}.csv` — yalnızca 24 özellik.",
        "- `datasets/raw/data.csv` — orijinal dosyanın değiştirilmemiş kopyası.",
        "",
        "Bölmeler yeniden üretilmek üzere `prepare_datasets.py` içinde tanımlıdır. Betik yalnızca çıktı dosyalarını yeniden yazar; kökteki `data.csv` dosyasını değiştirmez.",
        "",
    ]
    (ROOT / "DATASET_PREPARATION_REPORT.md").write_text("\n".join(report), encoding="utf-8")

    print(f"Prepared {len(rows)} rows; exact duplicate rows={exact_duplicates}; missing cells={sum(missing.values())}")
    for task, s in summary.items():
        print(task, s["sizes"], "collision excess", s["collisions"])


if __name__ == "__main__":
    main()
