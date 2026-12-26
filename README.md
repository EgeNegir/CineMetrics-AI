# 🎬 CineMetrics AI

**CineMetrics AI**, henüz vizyona girmemiş filmlerin IMDb (TMDB `vote_average`) puanını yalnızca yapım öncesi bilinen parametrelerle tahmin eden, **uçtan uca veri sızıntısız (leakage-free)** bir makine öğrenmesi ve Streamlit web uygulamasıdır.

---

## 🧠 Proje Özeti

Bir filmin gişe hasılatı (`revenue`), oy sayısı (`vote_count`) veya popülerlik puanı (`popularity`) gibi metrikler yalnızca film vizyona girdikten sonra ortaya çıkar. Bu sütunların eğitimde kullanılması yapay olarak yüksek fakat gerçek dünyada geçersiz skorlar üretir (**target / post-release leakage**).

**CineMetrics AI**, bu problemi çözmek için yalnızca film yapım aşamasında bilinen **5 ön-vizyon özelliğini** kullanır:

| Özellik | Tür | Ön İşleme (Pipeline İçinde) |
| :--- | :--- | :--- |
| `budget` | Sayısal (`0` → `NaN`) | `SimpleImputer(strategy="median")` |
| `runtime` | Sayısal (`0` → `NaN`) | `SimpleImputer(strategy="median")` |
| `main_genre` | Kategorik (20 tür) | `OneHotEncoder(handle_unknown="ignore")` |
| `director` | Yüksek kardinaliteli kategorik | `TargetEncoder(target_type="continuous", smooth="auto", random_state=42)` |
| `lead_actor` | Yüksek kardinaliteli kategorik | `TargetEncoder(target_type="continuous", smooth="auto", random_state=42)` |

---

## 🛡️ Veri Sızıntısı (Data Leakage) Önlemleri

1. **Vizyon Sonrası Sütunların Dışlanması:** `revenue`, `vote_count` ve `popularity` sütunları modele kesinlikle alınmaz.
2. **Zamana Göre Bölme (Temporal Split):** `release_date` sütununa göre veri kronolojik olarak sıralanır; en eski **%80** (1916-09-04 – 2012-01-19) eğitim, en yeni **%20** (2012-01-19 – 2017-02-03) test seti olarak ayrılır. Böylece geçmiş filmlerle gelecek filmler tahmin edilir.
3. **Eğitim Setine Özgü Aykırı Değer Filtresi:** IQR filtresi (`[3.90, 8.70]`) **yalnızca eğitim setine** (`X_train`, `y_train`) uygulanır; test seti (`940` film) tamamen ham ve dokunulmamış bırakılır.
4. **Sıfırların Eksik Değer Olarak İşaretlenmesi:** `budget` ve `runtime` sütunlarındaki `0` değerleri `np.nan` yapılır ve medyan doldurma (`SimpleImputer`) yalnızca eğitim fold'ları üzerinde fit edilir.
5. **Tek Pipeline İçinde Kodlama:** `SimpleImputer`, `OneHotEncoder` ve `TargetEncoder` tek bir `ColumnTransformer + Pipeline` içinde çalışır; hem 5-fold CV hem de final eğitim sırasında her fold kendi istatistikleriyle fit edilir.
6. **Sızıntısız Arayüz Metadatası:** `artifacts/metadata.json` içindeki `directors`, `actors` istatistikleri ve `global_mean_score` (`6.2616`) **yalnızca eğitim setinden (`X_train`, `y_train`)** hesaplanır.

---

## 📊 Gerçek Test ve 5-Fold CV Metrikleri

Veri kaynağı: `tmdb_5000_movies.csv` + `tmdb_5000_credits.csv` (`4,700` temiz film → `3,760` ham eğitim / IQR sonrası `3,695` eğitim, `940` zamana göre ayrılmış test).

| Model | Test MAE | Test RMSE | Test R² | 5-Fold CV MAE | 5-Fold CV RMSE | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LinearRegression** *(Baseline, ölçekleme ile)* | `0.7246` | `0.9812` | `0.0984` | `0.5762` | `0.7341` | `0.2498` |
| **RandomForestRegressor** *(Ana Model, `n_estimators=200`)* | `0.7223` | `0.9855` | `0.0905` | `0.5823` | `0.7449` | `0.2270` |

> **Not:** Test setinin zamana göre ayrılmış olması (2012–2017 dönemi) nedeniyle yeni yönetmen/oyuncular için cold-start durumu oluşur ve test setinde aykırı puanlar filtrelenmez. Bu nedenle test metrikleri (`±0.72 MAE`) gerçek dünya belirsizliğini dürüst biçimde yansıtır ve arayüzde tahmin belirsizliği (`±0.72 MAE`) olarak gösterilir.

---

## 📁 Klasör Yapısı

```text
CineMetrics-AI-v2/
├── train.py                          # Veri temizleme, sızıntısız eğitim, değerlendirme ve artifact kaydı
├── app.py                            # Karanlık/fütüristik Streamlit web arayüzü
├── requirements.txt                  # Gerekli Python paketleri
├── README.md                         # Proje dokümantasyonu ve gerçek test metrikleri
├── .gitignore                        # Sanal ortam, önbellek ve büyük ham CSV filtreleri
├── logo.png                          # Uygulama logosu (opsiyonel)
└── artifacts/
    ├── cinemetrics_pipeline.pkl      # Eğitilmiş tam sklearn Pipeline (ColumnTransformer + RF)
    └── metadata.json                 # Yalnızca X_train/y_train tabanlı metadata ve metrikler
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Ortamı Hazırlama ve Bağımlılıkları Kurma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Modeli Eğitme (`train.py`)

Klasörde `temiz_film_verisi.csv` veya `tmdb_5000_movies.csv` + `tmdb_5000_credits.csv` dosyalarının bulunduğundan emin olun ve eğitimi başlatın:

```bash
python3 train.py
```

Bu komut test ve 5-fold CV metriklerini yazdırır ve `artifacts/cinemetrics_pipeline.pkl` ile `artifacts/metadata.json` dosyalarını üretir.

### 3. Web Uygulamasını Başlatma (`app.py`)

```bash
streamlit run app.py
```

Tarayıcıda açılan arayüzden yönetmen, başrol oyuncusu (veya `"✨ Farklı Bir İsim Gireceğim"` ile yeni isim), ana tür, bütçe ve süre bilgilerini seçerek IMDb puanı projeksiyonunu ve faktör analitik raporunu görüntüleyebilirsiniz.
