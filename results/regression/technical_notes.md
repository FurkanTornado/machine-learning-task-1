# Regresyon: teknik bulgular

- Hedef: `Curricular units 1st sem (grade)`. Mevcut split'ler kullanıldı: train 3539, validation 443, test 442.
- Train hedefindeki 588 yapısal sıfır aynen korundu. Hedef ve diğer akademik dönem alanları ortak veri yükleyicisi tarafından X dışında tutuldu.
- Train üzerinde `5`-fold shuffled KFold (seed=42) ile yalnızca CV RMSE hesaplandı. `make_model_pipeline` ön işlemeyi fold'un train kısmında fit etti.
- Sabit ayarlar: DummyRegressor(strategy='mean'); Ridge(alpha=1.0); RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1). Hiperparametre araması yapılmadı.
- CV RMSE ile seçilen model: **Ridge** (4.245). Validation ara kontrolünde en düşük RMSE Random forest için 3.912; CV seçimi değiştirilmedi. Seçilen modelin validation RMSE'si 3.972. Ayarlar ve seçim test sonuçlarına bakılmadan sabitlendi.
- Test baseline karşılaştırması: seçilen model RMSE 4.079 (-10.8% vs baseline), MAE 2.696 (-18.6%), R² 0.200 (baseline farkı +0.206).
- Uyum yorumu: Eğitim RMSE'si (3.992) ile 5-fold CV RMSE (4.245) yakın; belirgin bir aşırı uyum sinyali yok. Test kümesinde ortalama baseline'dan daha iyi sonuç verdi. Random Forest train RMSE'si 2.245, CV RMSE'si 4.279 (90.7% daha yüksek); bu belirgin aşırı uyum sinyalidir. Seçilen modelin test R²'si 0.200 ile açıklayıcılık sınırlı; grafikteki ortalamaya çekilme, sıfır notlarda fazla ve üst notlarda eksik tahmin eğilimi kalan eksik uyum sinyalini gösteriyor.
- **MAPE hesaplanmadı:** hedefte yapısal 0 notları bulunuyor; MAPE bu gözlemlerde tanımsızdır ve küçük/sıfır paydalar sonucu anlamsızlaştırır. Sıfırları silmek veya hedefe epsilon eklemek yerine MAE, MSE, RMSE ve R² raporlandı.
- Test bölümü, seçim ve ayarlar sabitlendikten sonra her model için tek nihai metrik/prediction geçişinde kullanıldı.
