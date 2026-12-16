# Kümeleme: teknik bulgular

- Girdi: mevcut clustering train bölmesinin ortak altyapıdan gelen 18 özelliği. İki hedef ve akademik dönem alanları `X` dışında; gözetimli metrik veya baseline kullanılmadı.
- 14 nominal sütun one-hot kodlandı; 4 sayısal/sıralı sütun StandardScaler ile ölçeklendi. Encoder, scaler ve K-Means merkezleri yalnızca train üzerinde fit edildi. Validation/test bölmelerinde yeniden fit veya seçim yapılmadı.
- Train üzerinde k=2–8 karşılaştırıldı. Seçilen **k=2**: silhouette=0.1546, en yüksek silhouette k=2; inertia dirsek tahmini k=4 (o k'de silhouette=0.1077). k=2 seçimi en iyi ayrışma ölçüsünü ve daha yalın profilleri korur; k=4 dirseği daha fazla inertia azaltımı sağlar, fakat silhouette düşüktür. Bu iki görünüm arasındaki ödünleşim seçim gerekçesidir.
- K-Means ayarları: `n_init=20`, `random_state=42`, Lloyd algoritması.
- Kategori profilleri sayımları mevcut train gözlemlerinden hesaplandı. `(empty string)` varsa kaynak CSV'deki boş metin kategorisini belirtir; eksik veri üretimi/doldurma yapılmadı.

## Öğrenci profilleri

- Küme 0: 2039 öğrenci (%76.8); Application order ort. 1.9; Previous qualification (grade) ort. 133.3; Admission grade ort. 127.3; Age at enrollment ort. 19.7. Öne çıkan mod kategoriler: Application mode: 1 (50.0%); Course: 9500 (19.7%); Displaced: 1 (65.8%); Marital status: 1 (99.1%).
- Küme 1: 615 öğrenci (%23.2); Application order ort. 1.1; Previous qualification (grade) ort. 130.4; Admission grade ort. 125.9; Age at enrollment ort. 34.6. Öne çıkan mod kategoriler: Application mode: 39 (64.2%); Course: 9991 (23.3%); Displaced: 0 (82.4%); Marital status: 1 (54.5%).
