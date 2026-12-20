# IoT ağ trafiğinde bir veri kümesi, üç problem

**BMM4111 - Makine Öğrenmesi / 2026 Güz**  
**Aleyna Geçit**  
Balıkesir Üniversitesi, Bilgisayar Mühendisliği

RT-IoT2022 üzerinde normal/saldırı sınıflandırması, bağlantı süresi regresyonu
ve gözetimsiz trafik kümelemesi. Çalışma tamamlanmış bağlantı özetlerini kullanır;
canlı ağa bağlanmaz veya saldırı engellemez. Başarı, bu veri kümesinde ayrılan
gruplar üzerinde ölçülür; başka kurum, zaman ve cihazlara genelleme sınanmamıştır.

## Çalıştırma

### Google Colab

1. https://colab.research.google.com adresinde **Dosya > Not defteri yükle** ile
   `IoT_ML_F26.ipynb` dosyasını açın.
2. **Çalışma zamanı > Tümünü çalıştır** seçin. CPU yeterlidir; GPU gerekmez.
3. İlk hücre gerekli paket sürümlerini kontrol eder. Kurulumdan sonra sürüm
   uyuşmazlığı olursa çalışma zamanını yeniden başlatıp tekrar tümünü çalıştırın.
4. Yerel `data/RT_IOT2022.csv.gz` bulunmazsa defter özgün veriyi UCI'dan indirir
   ve SHA-256 doğrular. İlk indirme internet gerektirir.
5. Grafikler defterde görünür; sonuçlar çalışma dizininin `results/` klasörüne
   kaydedilir. Teslim edilen defterin mevcut çıktıları gerçek çalıştırmadan gelir.

### Yerel Python

Python 3.11 veya üzeri önerilir. Terminali bu dosyanın bulunduğu klasörde açın:

```bash
python -m venv .venv
```

Sanal ortamı etkinleştirin. Windows PowerShell'de `.venv\Scripts\Activate.ps1`,
Linux/macOS'ta `source .venv/bin/activate` kullanılır. Ardından:

```bash
python -m pip install -r requirements.txt
python run_experiment.py
python validate_results.py
```

Paket içindeki sıkıştırılmış veriyle ikinci kullanımda ağ bağlantısı gerekmez.
İşlem süresi bilgisayara göre değişir. Sürüm bilgileri `results/environment.json`
içinde bulunur; temel rastgelelik tohumu 42'dir.

## Veri ve görevler

- Kaynak: https://archive.ics.uci.edu/dataset/942/rt-iot2022
- Veri DOI: https://doi.org/10.24432/C5P338
- Yazarlar: B. S. Sharmila ve Rohini Nagapadma.
- Lisans: CC BY 4.0; veri atfı `DATA_SOURCE.md` içindedir.
- Ham dosya: 123.117 satır; 83 özellik, bir sınıf etiketi ve bir CSV sıra sütunu.
- Ortak X: 39 sayısal + 2 kategorik (`proto`, `service`) = 41 özellik.
- Sınıflandırma y: 0 normal, 1 saldırı. `Thing_Speak`, `MQTT_Publish`,
  `Wipro_bulb` normal kabul edilir; diğer 9 özgün etiket saldırıdır.
- Regresyon y: `flow_duration`, saniye cinsinden sayısal bağlantı süresi.
- Kümeleme: yalnız ortak X; hedefler model girdisi veya küme sayısı seçiminde yoktur.

## Deney tasarımı ve sınırları

`flow_duration`, `Attack_type`, türetilmiş sınıf, CSV sıra numarası ve portlar
X'te bulunmaz. Süreyi geri hesaplatabilen hız ve zaman alanları ile zaman
eşiklerine dayalı subflow/bulk özetleri de bütün görevlerden çıkarılır.
Çıkarılan alanların gerekçeleri `results/excluded_features.csv` dosyasındadır.

Özgün dosyada sıra numarası hariç 5.195 tam satır tekrarı vardır. Ayrıca seçilen
41 özellik ve iki hedef aynı olduğunda bu modelleme kaydı bir kez tutulur.
Bu ikinci tanıma göre **17.533 benzersiz modelleme kaydı** kalır. Bunlar ham
dosyada mutlaka hatalı mükerrer satır demek değildir; gözlem temsillerinin
tekrarıdır. Tekilleştirme, ham trafikteki sınıf sıklığını değiştirir: ham veride
saldırı çoğunluktayken modelleme verisinde normal çoğunluktadır. Sonuçlar bu
tekilleştirilmiş çalışma evreni için yorumlanmalıdır.

Aynı X farklı hedeflerle bulunabilir; bu kayıtlar silinmez. Aynı X'e sahip
tüm kayıtlar bir grup olarak tutulur. 18 girdi grubunda her iki sınıf da vardır;
seçilen özetten her örneğin kusursuz ayrılması beklenmez.

Sabit seed'li **StratifiedGroupKFold** ile ilk dış kat yaklaşık %20 test olarak
ayrılır; başarıya bakılarak kat seçilmez. Eğitimde üç grup korumalı CV katı
kullanılır. Sınıflandırma ve regresyon aynı satırları/bölmeleri kullanır. Ölçek,
eksik değer doldurma, kategorik kodlama ve sabit alan eleme her CV eğitim
katında Pipeline içinde yeniden öğrenilir. Test yalnız son değerlendirmededir.
GridSearchCV çıktısındaki `mean_test_score` adı iç CV doğrulama skorudur;
ayrı tuttuğumuz son test kümesinin sonucu değildir.
CSV'de gerçek oturum/cihaz/zaman kimliği olmadığı için bunlara göre bağımsızlık
iddia edilmez; gruplama yalnız aynı gözlenen X'lerin bölmeler arası tekrarını önler.

## Modeller ve ölçütler

| Görev | Modeller | Seçim | Son değerlendirme |
|---|---|---|---|
| Sınıflandırma | MLP/ANN ve Random Forest; çoğunluk baseline | Eğitim CV macro F1 | Accuracy, precision, recall, F1; sınıf bazlı ve macro; karmaşıklık matrisi |
| Regresyon | Ridge ve Random Forest; ortalama ve medyan baseline | Eğitim CV MAE (özgün saniye) | MAE, MSE, RMSE, R²; eğitim/test ve gerçek-tahmin |
| Kümeleme | KMeans, k=2..8 | Eğitim X'inde örneklem silhouette; dirsek grafiği de gösterilir | Hedefsiz küme profilleri ve PCA gösterimi |

ANN: `(32,)` ve `(64, 32)` mimarileri, `alpha=0.001/0.01`. Otomatik satır
bazlı iç doğrulama oluşturmamak için `early_stopping=False`; durma eğitim
kaybına dayanır. Yakınsama uyarıları gizlenmez, `results/fit_warnings.json`
içinde saklanır. ANN eğitim kaybı ve epoch sayısı çıktılardadır.

Sayılar log1p ile dönüştürülüp standartlaştırılır. Geçerli uç süreler silinmez.
Ridge log hedefle, Random Forest özgün ve log hedef seçenekleriyle eğitimde
karşılaştırılır. Hedef dönüşümünden sonra metrikler yeniden saniye ölçeğindedir.
Sıfır ve çok küçük süreler nedeniyle MAPE raporlanmaz. MAE saniye, MSE saniye²,
RMSE saniye cinsindedir. Negatif R² çıkması geçerli bir sonuçtur; açıklanmalıdır.

Kümeleme yalnız eğitim X'iyle yapılır. Silhouette hesabında seed 42 ile en çok
2.000 örnek kullanılır; yaklaşık bir iç ölçüttür. PCA sadece gösterim içindir.
Bir küme saldırı etiketi veya kanıtlanmış yeni saldırı türü değildir.

## Dosyalar

- `IoT_ML_F26.ipynb`: açıklamalar, çalışan hücreler, gerçek sonuçlar ve grafikler.
- `run_experiment.py`: defterin deney kodunun Python sürümü.
- `requirements.txt`: sürümler.
- `data/RT_IOT2022.csv.gz`: değişmeden sıkıştırılmış kaynak veri.
- `results/`: sayısal sonuçlar, tüm CV denemeleri, seçim kayıtları, bölme
  manifestosu, veri denetimi ve grafikler.
- `validate_results.py`: çıktı tutarlılığı ve sızıntı denetimi.
