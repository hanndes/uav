# Mac koşu adımları

Bu Mac'teki koşu düzeni: veri `~/uav_data` içinde, UAV123 klasörünün adı `UAV123_10fps_14`.
Genel açıklama ve ekip için düzen README'nin "B. Tüm YOLOE sürümlerini çalıştır" bölümünde.

Hepsini **aynı terminal penceresinde** sırayla çalıştır. Bir komut bitmeden (komut satırı geri gelmeden) sonrakine geçme.

**Protokol (danışmanın belirlediği):** her model **5 kez** koşulur, sonuçlar **ortalama ± standart sapma** olarak raporlanır.
Toplam süre yaklaşık **6-7 saat**; adım 3 tek komut, kendi kendine ilerler (gece çalıştırılabilir).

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

## 3. Asıl koşular: 5 tur, dönüşümlü (tek komut, ~6-7 saat)
Her turda 6 model sırayla koşulur; her model önce UAV123'ü (14 sekans), sonra Drone Detection Dataset'i (6 video) koşar.
Bu 5 kez tekrarlanır (5 tur).

- **Neden dönüşümlü:** Aynı modeli 5 kez art arda değil, önce 6 modeli birer kez, sonra tekrar... şeklinde koşuyoruz.
  Zamanla değişen koşullar (ısınma, arka plan işleri) tek bir modele yığılmaz, bütün modellere eşit dağılır.
- **Soğuma:** Her model koşusundan sonra 5 dakika boşta beklenir (`sleep 300`). `caffeinate -i` uykuyu engeller ama
  soğumayı engellemez; bekleme sırasında ekran kararabilir.
- **Videolar:** Kutulu çıktı videoları yalnız 1. turda kaydedilir (`--no_video` 2-5. turlarda). Video yazma süresi hız
  ölçümüne girmez; bu yalnız toplam süreyi kısaltır.
- **Her tur ayrı dosyaya** yazılır, satırlar karışmaz.
- Ekranda hangi tur ve modelde olduğun saatle birlikte yazar. Tüm çıktı ayrıca `kosu_log.txt`'ye kaydedilir
  (hata olduysa sonradan oradan bakılır).

```bash
caffeinate -i sh -c 'for tur in 1 2 3 4 5; do if [ $tur -gt 1 ]; then V=--no_video; else V=; fi; for m in yoloe-v8s-seg.pt yoloe-v8m-seg.pt yoloe-11s-seg.pt yoloe-11m-seg.pt yoloe-26s-seg.pt yoloe-26m-seg.pt; do echo "=== Tur $tur/5: $m ($(date +%H:%M)) ==="; python3 eval_vp.py --root $UAV --model $m $V --tester "Hande" --out results_mac_uav123_tur$tur.tsv; python3 eval_vp.py --dataset dronedet --model $m --tester "Hande" --out results_mac_dronedet_tur$tur.tsv; sleep 300; done; done' 2>&1 | tee kosu_log.txt
```
Bitene kadar Mac'i kullanma. Komut satırı geri geldiğinde 5 turun hepsi bitmiş demektir.

---

## Sonunda oluşacak dosyalar
- `results_mac_uav123_tur1.tsv` ... `results_mac_uav123_tur5.tsv`: her biri 6 model x (14 sekans + ORTALAMA) = 90 satır
- `results_mac_dronedet_tur1.tsv` ... `results_mac_dronedet_tur5.tsv`: her biri 6 model x (6 video + ORTALAMA) = 42 satır
- `kosu_log.txt`: koşunun tüm ekran çıktısı
- `videos/`: 1. turun kutulu videoları
- `isinma.tsv`: kullanılmaz, silinebilir

Sonra bu 10 dosyadan her model için ortalama ± standart sapma tablosu çıkarılır.

## Dikkat
- Terminali kapatırsan 1. adımı tekrar çalıştır.
- Bir komut hata verirse sonrakine geçme, hatayı kontrol et.
- Komutu yarıda kesip yeniden başlatırsan tur dosyalarına satırlar iki kez eklenir; yeniden başlatmadan önce
  `results_mac_*_tur*.tsv` dosyalarını sil.
- Doğruluk (mIoU, Success, Recall) koşullardan etkilenmez, model deterministiktir: 5 turda aynı çıkması beklenir.
  Turlar arasında değişen hız (Latency, FPS, hız oranı) olur; raporda ortalama ± standart sapma verilir.
