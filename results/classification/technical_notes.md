# Sınıflandırma: teknik bulgular

## Bulgular

- Train dağılımı: Dropout 995 (%32.1), Enrolled 556 (%18.0), Graduate 1546 (%49.9). Sınıflar dengesiz; ağırlıklandırma veya yeniden örnekleme uygulanmadı.
- CV Macro F1: çoğunluk baseline 0.222 (std 0.000), seçilen mlp_64_32 0.456 (std 0.021); fark +0.234. Test Macro F1: baseline 0.222, seçilen model 0.499 (fark +0.277).
- ANN mimarileri: (32,) CV Macro F1 0.448 (std 0.037); (64, 32) 0.456 (std 0.021). CV'de (64, 32) mimarisi 0.008 Macro F1 farkıyla önde; test Macro F1 ise (32,) için 0.467, (64, 32) için 0.499.
- Yakınsama: Seçilen ANN, 5 fold'un 5'inde yakınsama koşulunu sağladı; tam train fit durumu: converged (36.0 iterasyon).
- Uyum: Random Forest train Macro F1 1.000, CV 0.444 (fark 0.556); bu güçlü aşırı uyum göstergesi. MLP (32,) train-CV farkı 0.071, MLP (64, 32) farkı 0.119. ANN train skorları düşük kalmadığından belirgin eksik uyum bulgusu yok; CV başarımı yine de orta düzeyde.
- Test Macro F1 (tek nihai değerlendirme): dummy_most_frequent 0.222, random_forest 0.450, mlp_32 0.467, mlp_64_32 0.499.
- ANN Macro F1 mimari farkı 0.008; bu, fold std değerleriyle kıyaslandığında sınırlı. Validation yalnız CV ile seçilen mlp_64_32 için ara kontrol oldu (Macro F1 0.494); seçimi etkilemedi. Tüm sabit adaylar testte bir kez puanlandı; nihai model CV seçimiyle belirlendi.

## Dosyalar

- `metrics.csv`: CV ortalama/std, train, validation ve nihai test metrikleri.
- `cv_fold_metrics.csv`: fold bazında metrik ve ANN yakınsama durumu.
- `model_selection.csv` ve `class_distribution.csv`: seçim ve split dağılımları.
- `confusion_matrix_*_test.png`: tüm sabit adaylar için test confusion matrix grafikleri.
