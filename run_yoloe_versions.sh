#!/bin/bash
# Tüm YOLOE sürümlerini aynı sekanslarda çalıştırır (yalnız tespit).
# Kullanım:  bash run_yoloe_versions.sh "Ad Soyad"
# Veri: proje içindeki uav_data/ (başka yerdeyse DATA_ROOT ile ver).

# 1. argüman: adın (sonuç tablosunda "Testi Yapan" sütunu)
TESTER="$1"
# 2. argüman (isteğe bağlı): YOLOv8n süresi (ms). Boşsa eval_vp.py ref_ms.json'dan okur ya da bir kez kendisi ölçer
REF_MS="$2"
# Sekans listesi yok: eval_vp.py UAV123_10fps klasöründeki TÜM sekansları çalıştırır.
# (Hangi sekansların denenmesini istiyorsan yalnız onları klasörde bırak.)
# Karşılaştırılacak 6 YOLOE sürümü: v8 / 11 / 26 ailesi x s,m boyutları (l boyutları PC'yi yorduğu için çıkarıldı)
MODELS="yoloe-v8s-seg yoloe-v8m-seg \
        yoloe-11s-seg yoloe-11m-seg \
        yoloe-26s-seg yoloe-26m-seg"

# Her model için aynı sekansları sırayla çalıştır
for M in $MODELS; do
  echo "=== $M ==="
  # (bir model hata verirse "HATA" yazıp sıradaki modele geçer)
  python3 eval_vp.py --model "$M.pt" \
      --tester "$TESTER" ${REF_MS:+--ref_ms $REF_MS} \
      --out results_yoloe_tek.tsv || echo "HATA: $M atlandı"
done