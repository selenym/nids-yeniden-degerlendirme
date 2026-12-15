# Makine Öğrenmesi Tabanlı Ağ Saldırı Tespit Sistemlerinin Yeniden Değerlendirilmesi

Bitirme projesi (BİLG7001). Yaygın NIDS modellerini (Random Forest, XGBoost, MLP) dört eksende yeniden sınar:

1. **Veri kalitesi:** ham (CIC-IDS2017, CSE-CIC-IDS2018) ve etiketleri düzeltilmiş (LycoS-IDS2017, LycoS-Unicas-IDS2018) veri
2. **Veri setleri arası genelleme:** bir yılın verisiyle eğitip diğer yılın verisinde test
3. **Adversarial saldırı:** kısıtlı (gerçekçi) ve kısıtsız PGD, ağaç modellerine aktarım saldırısı
4. **Adversarial eğitim** ve temiz veride maliyeti (ağaç modelleri için tek ve karışık güçte; MLP için PyTorch ile standart PGD tabanlı eğitim)

Ayrıca karar eşiğinin az sayıda etiketli örnekle ayarlandığı ek bir analiz (E5) içerir.

Not: Veri setleri arası (çapraz) test ayrı bir deney (E2) olarak değil, E1 ile birlikte `02_E1_temel_model.ipynb` içinde yapılmıştır; bu nedenle numaralandırmada E2 yoktur.

## Dosyalar

Tüm dosyalar deponun ana dizinindedir.

| Dosya | İçerik |
|---|---|
| `prepare_data.py` | Bir veri setinin CSV dosyalarını okur, temizler, etiketler; tekrar ve etiket çakışmalarını sayar |
| `align_pair.py` | İki veri setinin öznitelik adlarını eşler, ortak öznitelik kümesini çıkarır |
| `01_…` – `09_…ipynb` | Deneyler, çalıştırma sırasına göre numaralı |
| `e*_*.csv` | Deneylerin ham sonuçları (her satır bir ölçüm) |
| `tablo*.csv`, `grafik*.png` | Rapordaki tablolar ve şekiller |
| `oznitelik_gruplari.csv` | Saldırganın değiştirebileceği öznitelikler ve gerekçeleri |

## Çalıştırma sırası

Tüm not defterleri Google Colab için yazılmıştır ve Google Drive'da `MyDrive/proje/` klasörünü kullanır. `01_veri_hazirlik.ipynb`, iki `.py` betiğinin bu klasörde durmasını bekler. Başka bir klasör kullanılacaksa her not defterinin "AYARLAR" hücresindeki yollar değiştirilmelidir.

| # | Not defteri | Ne yapar | Çıktı (Drive'da) |
|---|---|---|---|
| 1 | `01_veri_hazirlik.ipynb` | Dört veri setini hazırlar ve çiftleri hizalar | `prepared/`, `aligned/` |
| 2 | `02_E1_temel_model.ipynb` | Random Forest: aynı veri seti, çapraz ve ortak saldırı türleriyle test | `results/e1_*.csv` |
| 3 | `03_oznitelik_gruplari.ipynb` | Saldırganın değiştirebileceği öznitelikleri belirler (elle kontrol edilmeli) | `results/oznitelik_gruplari.csv` |
| 4 | `04_E3_saldiri.ipynb` | Üç model; kısıtlı ve kısıtsız PGD; aktarım saldırısı | `results/e3_*.csv` |
| 5 | `05_E4_adv_egitim.ipynb` | Adversarial eğitim, maliyet ve kazanç | `results/e4_*.csv` |
| 6 | `06_E5_esik_ayari.ipynb` | Hedef ağdan K etiketli örnekle eşik ayarı | `results/e5_*.csv` |
| 7 | `07_E6_karisik_adv.ipynb` | Ağaç modelleri için karışık güçte adversarial eğitim; farklı mimarideki vekille test | `results/e6_*.csv` |
| 8 | `08_rapor_tablolari.ipynb` | E1–E5 tablolarını (ortalama ± sapma) ve şekillerini üretir; model eğitmez | `results/rapor/` |
| 9 | `09_E7_mlp_adv_egitim_pytorch.ipynb` | MLP için PyTorch ile standart adversarial eğitim (her eğitim adımında PGD); gradyan gizleme kontrolleri. Colab'da GPU (T4) seçilmesi önerilir | `results/e7_*.csv` |

Deney not defterlerinde `SEEDS = [0]` ile hızlı deneme yapılabilir; rapordaki sonuçlar `SEEDS = [0, 1, 2]` ile alınmıştır.

## Veri setleri

Veri setleri boyutları ve lisansları nedeniyle depoda yoktur.

| Veri seti | Kaynak | Klasör |
|---|---|---|
| CIC-IDS2017 | Canadian Institute for Cybersecurity, "MachineLearningCSV" dosyaları | `data/cic2017/` |
| CSE-CIC-IDS2018 | AWS açık veri deposu `s3://cse-cic-ids2018/`, yalnızca `Processed Traffic Data for ML Algorithms/` klasörü (`aws s3 sync --no-sign-request`) | `data/cic2018/` |
| LycoS-IDS2017 | LycoS-IDS2017 GitHub deposundaki `labelling.py` betiği LycoSTand çıktıları üzerinde çalıştırılarak üretilir | `data/lycos2017/` |
| LycoS-Unicas-IDS2018 | Yazarların paylaştığı Google Drive dosyası (Cantone vd., 2024), `gdown` ile indirilir | `data/lycos2018/` |

Not: Yayımlanan CSE-CIC-IDS2018 CSV dosyalarının bir kısmı 1.048.575 satırda kesiktir; proje bu sürümü olduğu gibi kullanır.

## Gereksinimler

Python 3 ve `requirements.txt` içindeki paketler; E7 için ayrıca PyTorch (Colab'da hazır kuruludur). Colab'da bu paketlerin çoğu hazır kuruludur. Ücretsiz Colab'ın bellek sınırı nedeniyle not defterlerinde satır sınırları (`TRAIN_CAP`, `FAMILY_CAP`, `BENIGN_CAP`) vardır.

## Üretken yapay zekâ kullanımı

Kodun ve raporun hazırlanmasında Anthropic'in Claude asistanı kullanılmıştır; ayrıntılar final raporunun Ek D bölümündedir.
