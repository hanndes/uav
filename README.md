# YOLOE Tespit Karşılaştırması

YOLOE (görsel istem) tespit modellerinin ortak değerlendirme script'leri (yalnız tespit: takip, doğrulayıcı ya da hareket kapısı yok). Herkes aynı script'i,
aynı veriyle çalıştırır. Sonuçlar ekip tablosuna yapıştırılır.

## Kurulum

```bash
pip3 install -U ultralytics
```

### 1. Veriyi indir
Google Drive'daki `uav_data` klasörünü indir: **<DRIVE BAĞLANTISI>**

İçinde iki şey var:
- `UAV123_secili_14.zip`: seçilmiş 14 UAV123 sekansı (kareler + anotasyonlar)
- `drone_detection_dataset/`: 8 video (Video_V = görünür, Video_IR = kızılötesi; drone, kuş, uçak, helikopter). Her videonun yanında
  kare başına gerçek kutuları içeren `<video>_LABELS.mat` anotasyon dosyası var (MATLAB groundTruth; script kendisi okur).

İstediğin yere koyabilirsin. Klasörün adını ve içindeki düzeni değiştirme.

### 2. Zip'i açmana gerek yok
`UAV123_secili_14.zip` dosyası `uav_data` klasöründe kalsın. Script'ler (`eval_vp.py`, `check_data.py`) ilk çalıştırmada zip'i kendisi açar. Sonuçta şu düzen oluşur:
```
uav_data/
├── UAV123_secili_14.zip          (açıldıktan sonra silinebilir)
├── UAV123_10fps/                 <- zip'ten çıkar
│   ├── anno/UAV123_10fps/*.txt
│   └── data_seq/UAV123_10fps/<sekans>/*.jpg
└── drone_detection_dataset/
    ├── Video_V/*.mp4 + *_LABELS.mat
    └── Video_IR/*.mp4 + *_LABELS.mat
```
### 3. (İsteğe bağlı) Veri klasörünü proje dışında tutuyorsan yolunu tanımla
Klasör projenin içindeyse (`uav/uav_data`) bu adım gerekmez, script'ler orayı kendisi bulur.
```bash
echo 'export DATA_ROOT=<indirdiğin yer>/uav_data' >> ~/.zshrc   # Linux: ~/.bashrc
source ~/.zshrc
```

### 4. Verinin eksiksiz indiğini kontrol et
```bash
python3 check_data.py
```
"Veri seti referansla aynı." görmelisin. Sorun çıkarsa eksik klasörü Drive'dan tekrar indir.

### 5. YOLOv8n referans hızı (otomatik)
"Hız oranı" sütunu için her bilgisayarda YOLOv8n'in hızı bir kez ölçülür. Bunu yapmana gerek yok:
`eval_vp.py` ilk çalıştırmada kendisi ölçer (`yolov8n.pt` iner) ve sonucu `ref_ms.json` dosyasına kaydeder.
Sonraki koşular bu dosyayı kullanır. Yeniden ölçmek istersen `ref_ms.json`'u sil.

## Çalıştırma

Komutları proje klasöründe (`uav/`) çalıştır. `"Ad Soyad"` yerine kendi adını yaz, sonuç tablosunda "Testi Yapan" sütununa gider.

### A. Önce küçük bir deneme (tek model, tek sekans)
```bash
python3 eval_vp.py --model yoloe-11s-seg.pt --seqs car7 --tester "Ad Soyad"
```
İlk çalıştırmada model dosyası otomatik indirilir (internet gerekir). Bittiğinde terminalde tek satır
özet görürsün (doğru %, yanlış %, emin değilim %, recall, ms) ve `results.tsv` dosyasına bir satır eklenir.
Hata yoksa B'ye geç.

### B. Tüm YOLOE sürümlerini çalıştır (asıl test)

Doğruluk sonuçları (mIoU, Success, Recall) donanımdan ve koşullardan etkilenmez: model deterministiktir, **bir kez** koşmak yeterli.
Hız sonuçları (Latency, FPS, hız oranı) ise ısınmaya ve arka plan işlerine duyarlıdır; bu yüzden her model 5 kez koşulur ve
aşağıdaki koşullara uyulur.

#### 0. Hazırlık
- Bilgisayar **şarja takılı**. Mac'te **Enerji Modu: Yüksek Güç** (pil menüsü; Pro/Max çipli MacBook Pro'larda var, yoksa en azından
  Düşük Güç kapalı). Fanı gerektiğinde kendisi hızlandırır, ayrı fan uygulaması gerekmez. Enerji modunu koşu boyunca değiştirme.
- Terminal dışındaki **tüm uygulamaları kapat** (tarayıcı, GitHub Desktop, IDE, Claude...). Koşu sürerken bilgisayarı kullanma.
- Raporda ölçüm koşulunu yaz: cihaz, çip, bellek, enerji modu, adaptöre bağlı mı (script tabloya yalnız "Apple arm (MPS)" yazar).
- Bilgisayar **soğuk** olsun. Sert, düz bir yüzeyde çalıştır.

#### 1. Terminali hazırla
Tüm komutları **aynı terminal penceresinde** çalıştır; terminali kapatırsan bu adımı tekrarla.
```bash
cd ~/Documents/GitHub/uav && export DATA_ROOT=<uav_data klasörünün yolu>
```
Veri proje içindeyse (`uav/uav_data`) `export` kısmı gerekmez. UAV123 klasörünün adı `UAV123_10fps` değilse
aşağıdaki UAV123 komutlarına `--root <UAV123 klasörünün yolu>` ekle.

#### 2. Isınma (sonucu kullanılmaz)
İlk koşulan model GPU henüz ısınmadığı için haksız biçimde yavaş ölçülebiliyor (Kaggle T4'te görüldü). Önce bir ısınma koşusu yap:
```bash
python3 eval_vp.py --model yoloe-11s-seg.pt --seqs car7 --tester "Ad Soyad" --out isinma.tsv
```
YOLOv8n hız referansı da bu koşuda ölçülüp `ref_ms.json`'a kaydedilir. Bitince **5 dakika bekle**.

#### 3. Asıl koşular: 5 tur, dönüşümlü (tek komut, ~6-7 saat)
Her model **5 kez** koşulur, sonuçlar **ortalama ± standart sapma** olarak raporlanır. Doğruluk 5 turda aynı çıkmalıdır
(model deterministik); turlar arasında değişen hızdır.

- **Dönüşümlü:** Aynı modeli 5 kez art arda değil, her turda 6 modeli sırayla koşuyoruz. Zamanla değişen koşullar
  (ısınma, arka plan işleri) tek bir modele yığılmaz, bütün modellere eşit dağılır.
- **Soğuma:** Her model koşusundan sonra 5 dakika boşta beklenir (`sleep 300`).
- **Videolar** yalnız 1. turda kaydedilir; video yazma süresi hız ölçümüne girmez, yalnız toplam süreyi kısaltır.
- Her tur ayrı dosyaya yazılır; tüm ekran çıktısı `kosu_log.txt`'ye de kaydedilir.

```bash
caffeinate -i sh -c 'for tur in 1 2 3 4 5; do if [ $tur -gt 1 ]; then V=--no_video; else V=; fi; for m in yoloe-v8s-seg.pt yoloe-v8m-seg.pt yoloe-11s-seg.pt yoloe-11m-seg.pt yoloe-26s-seg.pt yoloe-26m-seg.pt; do echo "=== Tur $tur/5: $m ($(date +%H:%M)) ==="; python3 eval_vp.py --model $m $V --tester "Ad Soyad" --out results_mac_uav123_tur$tur.tsv; python3 eval_vp.py --dataset dronedet --model $m --tester "Ad Soyad" --out results_mac_dronedet_tur$tur.tsv; sleep 300; done; done' 2>&1 | tee kosu_log.txt
```
Kendi kendine ilerler; bitene kadar bilgisayarı kullanma. Gece çalıştırılabilir.
Turları farklı günlerde ayrı ayrı koşmak istersen her tur için ayrı komut `KOSU_ADIMLARI.md`'de; başka bir gün
devam ederken önce hazırlık, terminal ve ısınma adımlarını tekrarla.

#### Notlar
- `caffeinate -i` (macOS) koşu boyunca bilgisayarın uykuya geçmesini engeller. Linux'ta `caffeinate -i sh -c '...'` yerine yalnız tırnak içini çalıştır.
- Mac dışında koşuyorsan dosya adlarındaki `mac` kısmını cihazına göre değiştir (ör. `results_t4_uav123.tsv`).
- `boat9` yalnız ilk 90 karesiyle koşar (tabloda `boat9:90`); ayar `eval_vp.py` başındaki `FRAME_LIMITS` listesinde.
- Sonuçlar dosyaların **sonuna eklenir**, üstüne yazılmaz. Her model için sekans satırları + 1 `ORTALAMA (N sekans)` satırı yazılır
  (her tur dosyası: UAV123 6 x 15 = 90 satır, Drone Detection 6 x 7 = 42 satır). Ortalama sekansları eşit ağırlıkla alır (kare sayısına bakmaz);
  Peak VRAM sütununda ortalama değil en yüksek değer vardır. Bu ortalama yalnız seçili sekanslar içindir, tüm UAV123 için değil.
- Komutu yarıda kesip yeniden başlatırsan satırlar iki kez eklenir; yeniden başlatmadan önce `results_mac_*_tur*.tsv` dosyalarını sil.
- Bir komut hata verirse sonrakine geçme, hatayı kontrol et.
- Sonunda oluşan dosyalar: `results_mac_uav123_tur1..5.tsv`, `results_mac_dronedet_tur1..5.tsv`, `kosu_log.txt` (ve silinebilir `isinma.tsv`).

### C. İstersen tek bir modeli ya da birkaç sekansı çalıştır
```bash
# yalnız seçtiğin sekanslar
python3 eval_vp.py --model yoloe-v8s-seg.pt --seqs car7 car4 person1 --tester "Ad Soyad"

# sekansın yalnız ilk N karesi (ör. boat9'un ilk 100 karesi)
python3 eval_vp.py --model yoloe-11s-seg.pt --seqs boat9:100 --tester "Ad Soyad"
```

### D. Drone Detection Dataset (etiketli videolar)
`drone_detection_dataset` içindeki videolar `_LABELS.mat` anotasyonlarıyla UAV123 gibi değerlendirilir: görsel istem
ilk karedeki gerçek kutudan verilir, sonraki karelerde mIoU / Success / Precision / Recall hesaplanır. Elle kutu seçmek gerekmez.
```bash
caffeinate -i python3 eval_vp.py --dataset dronedet --model yoloe-v8s-seg.pt --tester "Ad Soyad" --out results_dronedet.tsv
```
- `--seqs` verilmezse tek hedefli 6 video koşar: `IR_AIRPLANE_062 IR_DRONE_137 IR_HELICOPTER_054 V_DRONE_047 V_DRONE_078 V_HELICOPTER_061`.
- İki kuş videosu (`IR_BIRD_018`, `V_BIRD_005`) birden fazla kuş içerdiği için atlanır (tek hedef değerlendirmesine uymaz;
  listesi `eval_vp.py` başındaki `DD_MULTI`). Elle `--seqs V_BIRD_005` verilirse her karede ilk kutu kullanılır, sonucu güvenilir değildir.
- UAV123'te olduğu gibi model sonunda `ORTALAMA (6 sekans)` satırı yazılır. UAV123 sonuçlarıyla karışmasın diye ayrı dosyaya yaz.
- IR videoları termal ve 320x256; görünür videolar 640x512. Sonuçları IR / görünür diye ayrı yorumla.
- Yalnız seçtiklerin: `--seqs V_DRONE_047 IR_DRONE_137`.

### E. Etiketsiz kendi videon (yalnız FPS + kutulu çıktı videosu)
```bash
python3 eval_vp.py --dataset video --seqs <video yolu, DATA_ROOT'a göre> --init_box x,y,w,h --save_video --tester "Ad Soyad"
```
Etiket olmadığı için doğruluk metriği çıkmaz. `--init_box` ilk karedeki hedefin kutusu (sol üst x, y, genişlik, yükseklik).

## Sonuçlar nereye yazılır

| Ne | Nerede | Not |
|---|---|---|
| Sekans başına özet (tek satır) | terminal | |
| Sekans başına özet satırı (19 sütun) | `results_mac_uav123.tsv`, `results_mac_dronedet.tsv` (varsayılan `results.tsv`) | Her çalıştırmada sonuna eklenir, eskisi silinmez. Kendi dosyan için `--out results_adin.tsv` |
| Model ortalaması | aynı dosyada `ORTALAMA (N sekans)` satırı | Birden fazla sekans koşunca model sonunda eklenir |
| Kare kare sonuç | `results_frames/<model>/<sekans>.tsv` | Her koşuda otomatik. Aynı model + sekans tekrar koşarsa **üzerine yazılır** (yalnız son koşu kalır) |
| Kutulu çıktı videosu | `videos/<sekans>_<model>.mp4` | Yalnız zorlanılan sekanslar: `car12`, `car1_s`, `person13`, `boat9`. Tekrar koşarsa üzerine yazılır |

Özet satırlarını kopyalayıp ekip tablosuna (Google Sheets) doğrudan yapıştırabilirsin.

**Kare kare dosyanın sütunları:** `kare` (1'den başlar, `000001.jpg` = kare 1), `durum` (`dogru` / `yanlis` /
`emin_degil` / `hedef_yok`), `iou`, `guven` (seçilen adayın güveni), `aday_sayisi`, `hedef_adaylarda`
(hedef adaylardan birinde var mı), `sure_ms`. Hatanın hangi karelerde olduğunu görmek ve videoda o kareye bakmak için.

**Video renkleri:** gri = aday, yeşil = gerçek kutu, sarı = doğru seçim, kırmızı = yanlış seçim.
Video listesi `eval_vp.py` başındaki `VIDEO_SEQS`'te. `--save_video` tüm sekansları, `--no_video` hiçbirini kaydetmez.

## Metrik tanımları

| Metrik | Tanım |
|---|---|
| Success@0.5 | En yüksek güvenli adayın GT ile IoU ≥ 0.5 olduğu karelerin oranı |
| Yanlış % | Aday seçilmiş ama IoU < 0.5 |
| Emin değilim % | YOLOE o karede hiç aday bulamamış |
| Precision | Doğru / (Doğru + Yanlış) |
| mIoU | Ortalama IoU, emin değilim kareleri 0 sayılır |
| Recall | Hedefin YOLOE adayları arasında olduğu karelerin oranı |
| Latency | YOLOE çıkarımı, kare okuma hariç, ilk 10 kare ısınma |
| FPS | 1000 / Latency |
| YOLOv8n'e göre hız oranı | YOLOv8n süresi / modelin süresi (1'den küçükse YOLOv8n'den yavaş) |
| Ort. aday | Kare başına YOLOE'nin bulduğu aday kutu sayısı |
| GFLOPs / Param | Modelin işlem yükü (imgsz girdisiyle) ve parametre sayısı (milyon) |

Hedefin kadrajda olmadığı kareler (anotasyonda NaN / exist=0) metriklere girmez.

## Repoya gönderme
Veri klasörü (`uav_data`), videolar ve model ağırlıkları repoda tutulmaz (`.gitignore`). Yalnız kod, `data_manifest.json` ve
sonuç dosyaları gönderilir.