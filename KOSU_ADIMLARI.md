# Mac koşu adımları

Bu Mac'teki koşu düzeni: veri `~/Downloads/uav_data` içinde, UAV123 klasörünün adı `UAV123_10fps_14`.
Genel açıklama ve ekip için düzen README'nin "B. Tüm YOLOE sürümlerini çalıştır" bölümünde.

Hepsini **aynı terminal penceresinde** sırayla çalıştır. Bir komut bitmeden (komut satırı geri gelmeden) sonrakine geçme.

---

## 0. Hazırlık
Donanım: MacBook Pro, Apple M5 Pro, 16 GB. Raporda ölçüm koşulu olarak bunu yaz:
"adaptöre bağlı, Enerji Modu Yüksek Güç".

- Güç adaptörü takılı (menü çubuğundaki pil simgesi → "Güç Kaynağı: Güç Adaptörü").
- **Enerji Modu: Yüksek Güç** (pil simgesi → Enerji Modu). Fanı gerektiğinde kendisi hızlandırır, ayrı fan uygulaması gerekmez.
  Isınmadan son hız tekrarına kadar bu ayarı **değiştirme**.
- Terminal dışında **tüm uygulamaları kapat**: tarayıcı, GitHub Desktop, PyCharm ve **Claude** da (pil menüsünde
  "Önemli Ölçüde Enerji Kullananlar" listesinde görünüyordu). Bu dosyayı Claude olmadan okumak için terminalde
  `open KOSU_ADIMLARI.md` ya da Finder'da seçip boşluk tuşu.
- Koşu sürerken Mac'i kullanma.
- Mac soğuk olsun; sert, düz bir yüzeyde çalıştır.

## 1. Terminali hazırla
Terminali kapatırsan bu adımı tekrar çalıştır, yoksa veri bulunamaz.
```bash
cd ~/Documents/GitHub/uav && export DATA_ROOT=~/Downloads/uav_data && export UAV=~/Downloads/uav_data/UAV123_10fps_14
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

## 3. Asıl koşular (doğruluk + hız)
Her komut önce UAV123'ü (14 sekans), sonra Drone Detection Dataset'i (6 video) koşar.

**v8s**
```bash
caffeinate -i sh -c 'python3 eval_vp.py --root $UAV --model yoloe-v8s-seg.pt --tester "Hande" --out results_mac_uav123.tsv && python3 eval_vp.py --dataset dronedet --model yoloe-v8s-seg.pt --tester "Hande" --out results_mac_dronedet.tsv'
```
⏸ 5-10 dakika bekle

**v8m**
```bash
caffeinate -i sh -c 'python3 eval_vp.py --root $UAV --model yoloe-v8m-seg.pt --tester "Hande" --out results_mac_uav123.tsv && python3 eval_vp.py --dataset dronedet --model yoloe-v8m-seg.pt --tester "Hande" --out results_mac_dronedet.tsv'
```
⏸ 5-10 dakika bekle

**11s**
```bash
caffeinate -i sh -c 'python3 eval_vp.py --root $UAV --model yoloe-11s-seg.pt --tester "Hande" --out results_mac_uav123.tsv && python3 eval_vp.py --dataset dronedet --model yoloe-11s-seg.pt --tester "Hande" --out results_mac_dronedet.tsv'
```
⏸ 5-10 dakika bekle

**11m**
```bash
caffeinate -i sh -c 'python3 eval_vp.py --root $UAV --model yoloe-11m-seg.pt --tester "Hande" --out results_mac_uav123.tsv && python3 eval_vp.py --dataset dronedet --model yoloe-11m-seg.pt --tester "Hande" --out results_mac_dronedet.tsv'
```
⏸ 5-10 dakika bekle

**26s**
```bash
caffeinate -i sh -c 'python3 eval_vp.py --root $UAV --model yoloe-26s-seg.pt --tester "Hande" --out results_mac_uav123.tsv && python3 eval_vp.py --dataset dronedet --model yoloe-26s-seg.pt --tester "Hande" --out results_mac_dronedet.tsv'
```
⏸ 5-10 dakika bekle

**26m**
```bash
caffeinate -i sh -c 'python3 eval_vp.py --root $UAV --model yoloe-26m-seg.pt --tester "Hande" --out results_mac_uav123.tsv && python3 eval_vp.py --dataset dronedet --model yoloe-26m-seg.pt --tester "Hande" --out results_mac_dronedet.tsv'
```
⏸ 10 dakika bekle

## 4. Hız tekrarı (dönüşümlü, tek komut, ~2 saat)
Her model 2 sekansta (car7, person1) 3 kez daha koşulur; raporda medyan kullanılır.
Aynı modeli art arda değil **dönüşümlü** koşuyoruz (tur 1: 6 model sırayla, tur 2, tur 3): ısınma ve arka plan etkisi
tek bir modele yığılmaz, bütün modellere eşit dağılır. Her koşudan sonra 5 dakika boşta beklenir (`sleep 300`), Mac soğur.
`caffeinate -i` uykuyu engeller ama soğumayı engellemez; bekleme sırasında ekran kararabilir.
```bash
caffeinate -i sh -c 'for tur in 1 2 3; do for m in yoloe-v8s-seg.pt yoloe-v8m-seg.pt yoloe-11s-seg.pt yoloe-11m-seg.pt yoloe-26s-seg.pt yoloe-26m-seg.pt; do echo "=== Tur $tur: $m ==="; python3 eval_vp.py --root $UAV --model $m --seqs car7 person1 --tester "Hande" --out results_mac_hiz_tekrar.tsv; sleep 300; done; done'
```
Kendi kendine ilerler, bitene kadar Mac'i kullanma.

---

## Sonunda oluşacak dosyalar
- `results_mac_uav123.tsv`: UAV123, 6 model x (14 sekans + ORTALAMA) = 90 satır
- `results_mac_dronedet.tsv`: Drone Detection, 6 model x (6 video + ORTALAMA) = 42 satır
- `results_mac_hiz_tekrar.tsv`: 18 koşu x 2 sekans = 36 satır
- `isinma.tsv`: kullanılmaz, silinebilir

## Dikkat
- Terminali kapatırsan 1. adımı tekrar çalıştır.
- Bir komut hata verirse sonrakine geçme, hatayı kontrol et.
- Bir modeli yanlışlıkla iki kez koşturursan satırları iki kez eklenir; fazla satırları sil.
- Doğruluk (mIoU, Success, Recall) koşullardan etkilenmez, model deterministiktir. Yalnız hız (Latency, FPS, hız oranı) etkilenir.
