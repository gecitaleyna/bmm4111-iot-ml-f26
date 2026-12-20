# Veri kaynağı ve kullanım

Sharmila, B. S. ve Nagapadma, R. (2023). **RT-IoT2022 [Dataset]**.
UCI Machine Learning Repository. https://doi.org/10.24432/C5P338

- Resmî sayfa: https://archive.ics.uci.edu/dataset/942/rt-iot2022
- Dosya: https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip
- Lisans: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Lisans metni: https://creativecommons.org/licenses/by/4.0/
- Özgün CSV SHA-256:
  `956956c09c1764584fa08acd0f6876475626bcedcd6a6b1f8c492c2e9a2089ea`
- Erişim/kontrol tarihi: 17 Aralık 2026.

Paket içindeki gzip dosyası CSV içeriği değiştirilmeden sıkıştırılmıştır.
Analiz sırasında yapılan alan çıkarma ve tekilleştirme kaynak veriyi değiştirmez;
bu değişiklikler deneyin belgelendirilmiş modelleme adımlarıdır.

UCI önizlemesinde `service` türü ve normal sınıf sayılarıyla dosya arasında
tutarsızlık vardır. Bu çalışmada gerçek dosyanın alan türleri ve sayımları
esas alınır; dosyada Amazon Alexa etiketi bulunmaz.

## Alan anlamları için birincil teknik kaynak

Zeek FlowMeter geliştirici deposu:
https://github.com/zeek-flowmeter/zeek-flowmeter/blob/master/README.md

`flow_duration` bağlantı süresini saniye olarak tanımlar. Paket hızları süreyi
paydada kullanır. Subflow/bulk/active/idle alanları zaman eşiklerine dayanır.
Bu alanların X'ten çıkarılmasının gerekçesi budur. UCI sayfası Zeek/Flowmeter
kullanımını belirtir. İlgili makale araç adlandırmasını farklı verdiği için
burada ham dosyadaki alan isimleri ve UCI kaynak tanımı esas alınmıştır.

İlgili veri üreticilerinin makalesi:
Sharmila, B. S. ve Nagapadma, R. (2023).
Quantized autoencoder (QAE) intrusion detection system for anomaly detection
in resource-constrained IoT devices using RT-IoT2022 dataset.
Cybersecurity 6, 41. https://doi.org/10.1186/s42400-023-00178-5

Bu ödev makaledeki autoencoder deneyini tekrar etmez; ders yönergesine uygun
sınıflandırma, regresyon ve kümeleme görevlerini kurar. Makaledeki başarı
sayıları bu ödevin sonuçları olarak kullanılmamıştır.

