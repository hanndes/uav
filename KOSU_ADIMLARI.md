# Mac koşu adımları

Bu Mac'teki koşu düzeni: veri `~/uav_data` içinde, UAV123 klasörünün adı `UAV123_10fps_14`.
Genel açıklama ve ekip için düzen README'nin "B. Tüm YOLOE sürümlerini çalıştır" bölümünde.
Komutlar proje klasöründen (`uav/`) çalıştırılır; sonuçlar doğrudan `sonuclar/hande_m5pro/` klasörüne yazılır.

Hepsini **aynı terminal penceresinde** sırayla çalıştır. Bir komut bitmeden (komut satırı geri gelmeden) sonrakine geçme.

**Protokol (danışmanın belirlediği):** her model **5 kez** koşulur, sonuçlar **ortalama ± standart sapma** olarak raporlanır.
Toplam süre yaklaşık **6-7 saat**. Her tur ayrı bir komut (~1,2-1,5 saat), turlar farklı günlerde koşulabilir.

---

## 0. Hazırlık
Donanım: MacBook Pro, Apple M5 Pro, 16 GB. Raporda ölçüm koşulu olarak bunu yaz:
"adaptöre bağlı, Enerji Modu Yüksek Güç".

- Güç adaptörü takılı (menü çubuğundaki pil simgesi → "Güç Kaynağı: Güç Adaptörü").
- **Enerji Modu: Yüksek Güç** (pil simgesi → Enerji Modu). Fanı gerektiğinde kendisi hızlandırır, ayrı fan uygulaması gerekmez.
  Isınmadan son tura kadar bu ayarı **değiştirme**.
- Terminal dışında **tüm uygulamaları kapat**: tarayıcı, GitHub Desktop, PyCharm ve **Claude** da (pil menüsünde
  "Önemli Ölçüde Enerji Kullananlar" listesinde görünüyordu). Bu dosyayı Claude olmadan okumak için terminalde
  `open KOSU_ADIMLARI.md` ya da Finder'da seçip boşluk tuşu.
- Koşu sürerken Mac'i kullanma.
- Mac soğuk olsun; sert, düz bir yüzeyde çalıştır.

## 1. Terminali hazırla
Terminali kapatırsan bu adımı tekrar çalıştır, yoksa veri bulunamaz.
```bash
cd ~/Documents/GitHub/uav && export DATA_ROOT=~/uav_data && export UAV=~/uav_data/UAV123_10fps_14
```

## 2. Isınma (sonucu kullanılmaz)
Uzun süre boşta kalan GPU ilk işte tam hıza hemen çıkmaz, kütüphaneler de ilk seferde belleğe yüklenir. Bu yüzden ilk koşulan
model haksız biçimde yavaş ölçülebilir (Kaggle T4'te ilk koşulan v8s 31,8 ms çıktı, aynı boyuttaki diğerleri 18-20 ms).
Bu kısa koşu GPU'yu hazır hale getirir. Sonucu ayrı dosyaya (`isinma.tsv`) yazılır, asıl sonuçlarla karışmaz; sonra silinebilir.
YOLOv8n hız referansı da bu koşuda ölçülüp `ref_ms.json`'a kaydedilir.
```bash
python3 eval_vp.py --root $UAV --model yoloe-11s-seg.pt --seqs car7 --tester "Hande" --out isinma.tsv
```
⏸ 5 dakika bekle (ısınma koşusunun sıcaklığı dağılsın).

## 3. Asıl koşular: 5 tur, dönüşümlü (her tur ayrı komut, ~1,2-1,5 saat)
Her tur 6 modeli sırayla koşar; her model önce UAV123'ü (14 sekans), sonra Drone Detection Dataset'i (6 video) koşar.
5 tur yapılır, her tur ayrı bir komut.

- **Neden dönüşümlü:** Aynı modeli 5 kez art arda değil, her turda 6 modeli birer kez koşuyoruz. Zamanla değişen koşullar
  (ısınma, arka plan işleri) tek bir modele yığılmaz, bütün modellere eşit dağılır.
- **Soğuma:** Her model koşusundan sonra 5 dakika boşta beklenir (`sleep 300`). `caffeinate -i` uykuyu engeller ama
  soğumayı engellemez; bekleme sırasında ekran kararabilir.
- **Videolar:** Kutulu çıktı videoları yalnız 1. turda kaydedilir (2-5. turlarda `--no_video`). Video yazma süresi hız
  ölçümüne girmez; yalnız toplam süreyi kısaltır.
- **Sıra dengeleme:** Tur 1-2'de sıra v8s→26m; Tur 3 ters sırada, Tur 4 ve 5 farklı noktadan başlar. Böylece turun başı/sonu
  etkisi (ör. sona doğru biraz daha sıcak) hep aynı modele yazılmaz.
- **Her tur ayrı dosyaya** yazılır (`..._tur1.tsv` ... `..._tur5.tsv`); ekran çıktısı da `kosu_log_turN.txt`'ye kaydedilir.
- **Turlar arasında:** Aynı gün devam ediyorsan bir sonraki turu hemen başlatabilirsin (son modelden sonra zaten 5 dk mola var).
  **Başka bir gün devam ediyorsan:** önce 0, 1 ve 2. adımları (hazırlık, terminal, ısınma + 5 dk bekleme) tekrarla,
  sonra kaldığın turdan devam et. Isınma `ref_ms.json` varsa YOLOv8n'i yeniden ölçmez, sadece GPU'yu ısıtır.
- Bir tur yarıda kesilirse o turun iki dosyasını (`sonuclar/hande_m5pro/results_mac_uav123_turN.tsv`, `..._dronedet_turN.tsv`) silip
  turu baştan koş; yoksa satırlar iki kez eklenir.

**Tur 1 (videolar bu turda kaydedilir)**
```bash
caffeinate -i sh -c 'for m in yoloe-v8s-seg.pt yoloe-v8m-seg.pt yoloe-11s-seg.pt yoloe-11m-seg.pt yoloe-26s-seg.pt yoloe-26m-seg.pt; do echo "=== Tur 1/5: $m ($(date +%H:%M)) ==="; python3 eval_vp.py --root $UAV --model $m --tester "Hande" --out sonuclar/hande_m5pro/results_mac_uav123_tur1.tsv; python3 eval_vp.py --dataset dronedet --model $m --tester "Hande" --out sonuclar/hande_m5pro/results_mac_dronedet_tur1.tsv; sleep 300; done' 2>&1 | tee -a kosu_log_tur1.txt
```

**Tur 2**
```bash
caffeinate -i sh -c 'for m in yoloe-v8s-seg.pt yoloe-v8m-seg.pt yoloe-11s-seg.pt yoloe-11m-seg.pt yoloe-26s-seg.pt yoloe-26m-seg.pt; do echo "=== Tur 2/5: $m ($(date +%H:%M)) ==="; python3 eval_vp.py --root $UAV --model $m --no_video --tester "Hande" --out sonuclar/hande_m5pro/results_mac_uav123_tur2.tsv; python3 eval_vp.py --dataset dronedet --model $m --tester "Hande" --out sonuclar/hande_m5pro/results_mac_dronedet_tur2.tsv; sleep 300; done' 2>&1 | tee -a kosu_log_tur2.txt
```

**Tur 3**
```bash
caffeinate -i sh -c 'for m in yoloe-26m-seg.pt yoloe-26s-seg.pt yoloe-11m-seg.pt yoloe-11s-seg.pt yoloe-v8m-seg.pt yoloe-v8s-seg.pt; do echo "=== Tur 3/5: $m ($(date +%H:%M)) ==="; python3 eval_vp.py --root $UAV --model $m --no_video --tester "Hande" --out sonuclar/hande_m5pro/results_mac_uav123_tur3.tsv; python3 eval_vp.py --dataset dronedet --model $m --tester "Hande" --out sonuclar/hande_m5pro/results_mac_dronedet_tur3.tsv; sleep 300; done' 2>&1 | tee -a kosu_log_tur3.txt
```

**Tur 4**
```bash
caffeinate -i sh -c 'for m in yoloe-11s-seg.pt yoloe-11m-seg.pt yoloe-26s-seg.pt yoloe-26m-seg.pt yoloe-v8s-seg.pt yoloe-v8m-seg.pt; do echo "=== Tur 4/5: $m ($(date +%H:%M)) ==="; python3 eval_vp.py --root $UAV --model $m --no_video --tester "Hande" --out sonuclar/hande_m5pro/results_mac_uav123_tur4.tsv; python3 eval_vp.py --dataset dronedet --model $m --tester "Hande" --out sonuclar/hande_m5pro/results_mac_dronedet_tur4.tsv; sleep 300; done' 2>&1 | tee -a kosu_log_tur4.txt
```

**Tur 5**
```bash
caffeinate -i sh -c 'for m in yoloe-26s-seg.pt yoloe-26m-seg.pt yoloe-v8s-seg.pt yoloe-v8m-seg.pt yoloe-11s-seg.pt yoloe-11m-seg.pt; do echo "=== Tur 5/5: $m ($(date +%H:%M)) ==="; python3 eval_vp.py --root $UAV --model $m --no_video --tester "Hande" --out sonuclar/hande_m5pro/results_mac_uav123_tur5.tsv; python3 eval_vp.py --dataset dronedet --model $m --tester "Hande" --out sonuclar/hande_m5pro/results_mac_dronedet_tur5.tsv; sleep 300; done' 2>&1 | tee -a kosu_log_tur5.txt
```

Komut satırı geri geldiğinde o tur bitmiş demektir. Koşu sürerken Mac'i kullanma.

---

## 5. YOLOE + DINOv2 ön deneyi (`eval_dino.py`)
Doğruluğa bakılan bir ön deney; 5 tur ve koşu koşulları (uygulamaları kapatma, mola) gerekmez, süreler kaba fikir verir.
YOLOE adayları bulur, DINOv2 seçer. Seçim kuralları: `dino` (yalnız DINO benzerliği), `fusion` (YOLOE güveni + DINO
benzerliği, w=0.5), `gate` (YOLOE kararsızsa DINO).

**Tamamlananlar** (`sonuclar/hande_m5pro/results_dino_*.tsv`): 26s + DINO küçük (dino, fusion, gate), 26s + DINO orta (dino, fusion).

**Kalanlar** (öncelik sırasıyla; önce 26m + küçük DINO ve v8m):
```bash
caffeinate -i sh -c 'for c in yoloe-26m-seg.pt:dinov2_vits14:dino yoloe-26m-seg.pt:dinov2_vits14:fusion yoloe-26m-seg.pt:dinov2_vits14:gate yoloe-v8m-seg.pt:dinov2_vits14:dino yoloe-v8m-seg.pt:dinov2_vits14:fusion yoloe-26s-seg.pt:dinov2_vitb14:gate yoloe-26m-seg.pt:dinov2_vitb14:dino yoloe-26m-seg.pt:dinov2_vitb14:fusion yoloe-26m-seg.pt:dinov2_vitb14:gate; do m=${c%%:*}; r=${c#*:}; d=${r%%:*}; s=${r#*:}; echo "=== $m + $d + $s ($(date +%H:%M)) ==="; python3 eval_dino.py --root $UAV --model $m --verifier $d --select $s --no_video --tester "Hande" --out sonuclar/hande_m5pro/results_dino_uav123.tsv; python3 eval_dino.py --dataset dronedet --model $m --verifier $d --select $s --tester "Hande" --out sonuclar/hande_m5pro/results_dino_dronedet.tsv; done' 2>&1 | tee -a kosu_log_dino.txt
```
Yarıda durdurursan, yarım kalan kombinasyonun satırlarını (ORTALAMA satırı olmayan) iki dosyadan da sil; bir sonraki
seferde komuttan bitmiş kombinasyonları çıkar.

## Sonunda oluşacak dosyalar (`sonuclar/hande_m5pro/` içinde; loglar ve isinma.tsv proje kökünde)
- `results_mac_uav123_tur1.tsv` ... `results_mac_uav123_tur5.tsv`: her biri 6 model x (14 sekans + ORTALAMA) = 90 satır
- `results_mac_dronedet_tur1.tsv` ... `results_mac_dronedet_tur5.tsv`: her biri 6 model x (6 video + ORTALAMA) = 42 satır
- `kosu_log_tur1.txt` ... `kosu_log_tur5.txt`: her turun ekran çıktısı
- `videos/`: 1. turun kutulu videoları
- `isinma.tsv`: kullanılmaz, silinebilir
- `results_dino_uav123.tsv`, `results_dino_dronedet.tsv`: DINO ön deneyi

Sonra bu 10 dosyadan her model için ortalama ± standart sapma tablosu çıkarılır.

## Dikkat
- Terminali kapatırsan 1. adımı tekrar çalıştır.
- Bir komut hata verirse sonrakine geçme, hatayı kontrol et.
- Bir turu yarıda kesip yeniden başlatırsan o turun dosyalarına satırlar iki kez eklenir; yeniden başlatmadan önce
  o turun `results_mac_*_turN.tsv` dosyalarını sil.
- Doğruluk (mIoU, Success, Recall) koşullardan etkilenmez, model deterministiktir: 5 turda aynı çıkması beklenir.
  Turlar arasında değişen hız (Latency, FPS, hız oranı) olur; raporda ortalama ± standart sapma verilir.
