"""
Ekipteki herkesin veri setinin aynı olduğunu kontrol eder.

1) Hande (bir kez):  python3 check_data.py --make    -> data_manifest.json oluşturur, repoya commit'lenir
   (veri: proje içindeki uav_data/ ya da DATA_ROOT; zip açılmamışsa kendisi açar)
2) Herkes:           python3 check_data.py           -> kendi uav_data klasörünü manifest ile karşılaştırır

Her dosya için boyut, anotasyon dosyaları için ayrıca SHA-256 kontrol edilir
(kareler çok olduğu için yalnız sayı + toplam boyut karşılaştırılır).
"""
import argparse
import hashlib
import json
import os
import sys

# Veri seti klasörü: DATA_ROOT ortam değişkeni, yoksa bu dosyanın yanındaki "datasets"
ROOT = os.environ.get("DATA_ROOT",
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), "uav_data"))
# Referans listesi (Hande bir kez üretir, repoya konur; herkes kendi verisini buna göre kıyaslar)
MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_manifest.json")
# Bu uzantılı dosyalar anotasyon sayılır ve içeriği hash ile birebir kontrol edilir
ANNO_EXT = {".txt", ".json", ".mat", ".xml", ".csv"}
# Karşılaştırmaya girmeyecek macOS artıkları
SKIP = {".DS_Store"}
# İndirilen zip dosyasının kendisi karşılaştırmaya girmez (içeriği açılmış halde kontrol edilir)
SKIP_EXT = {".zip"}


def sha256(path):
    # Dosyanın parmak izi: içerik bir bayt bile farklıysa hash değişir. 1 MB parçalarla okur (bellek dostu).
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_unzipped(root):
    """UAV123_10fps yoksa ama UAV123_secili_*.zip varsa otomatik açar (referans da açılmış halden üretilir)."""
    import glob
    import zipfile
    if os.path.isdir(os.path.join(root, "UAV123_10fps")):
        return
    zips = sorted(glob.glob(os.path.join(root, "UAV123_secili_*.zip")))
    if zips:
        print(f"{os.path.basename(zips[0])} açılıyor (yalnız ilk seferde)...")
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(root)


def scan(root):
    """Klasör başına: dosya sayısı, toplam boyut; anotasyon dosyalarının hash'i."""
    folders, annos = {}, {}
    # Tüm alt klasörleri gez
    for dirpath, _, files in os.walk(root):
        # Gizli macOS dosyalarını atla
        files = [f for f in files if f not in SKIP and not f.startswith("._")
                 and os.path.splitext(f)[1].lower() not in SKIP_EXT]
        if not files:
            continue
        rel = os.path.relpath(dirpath, root)
        size = 0
        for f in files:
            p = os.path.join(dirpath, f)
            size += os.path.getsize(p)  # klasör toplam boyutu
            if os.path.splitext(f)[1].lower() in ANNO_EXT:
                annos[os.path.join(rel, f)] = sha256(p)
        folders[rel] = {"n_files": len(files), "bytes": size}
    return {"folders": folders, "annotations": annos}


def main():
    # --make: referansı üret / parametresiz: kendi verini referansla karşılaştır
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true", help="Referans manifest'i oluştur")
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        sys.exit(f"Veri klasörü bulunamadı (DATA_ROOT?): {args.root}")

    ensure_unzipped(args.root)
    print("Taranıyor (ilk seferde biraz sürebilir)...")
    cur = scan(args.root)

    # Hande'nin modu: o anki veriden referans listesini yazar
    if args.make:
        with open(MANIFEST, "w", encoding="utf-8") as f:
            json.dump(cur, f, indent=1, ensure_ascii=False, sort_keys=True)
        print(f"Manifest yazıldı: {MANIFEST} ({len(cur['folders'])} klasör, "
              f"{len(cur['annotations'])} anotasyon dosyası)")
        return

    if not os.path.exists(MANIFEST):
        sys.exit("data_manifest.json yok. Repoyu güncelleyin (git pull).")
    with open(MANIFEST, encoding="utf-8") as f:
        ref = json.load(f)

    # Herkesin modu: referanstaki her klasör ve anotasyon sende de aynı mı?
    problems = []
    for folder, info in ref["folders"].items():
        mine = cur["folders"].get(folder)
        if mine is None:
            problems.append(f"EKSİK KLASÖR: {folder}")
        elif mine != info:
            problems.append(f"FARKLI: {folder}  (beklenen {info['n_files']} dosya/{info['bytes']} B, "
                            f"sende {mine['n_files']} dosya/{mine['bytes']} B)")
    for anno, h in ref["annotations"].items():
        mine = cur["annotations"].get(anno)
        if mine is None:
            problems.append(f"EKSİK ANOTASYON: {anno}")
        elif mine != h:
            problems.append(f"ANOTASYON FARKLI: {anno}")
    # Sende olup referansta olmayan klasörler (örn. sonradan eklediklerin) sorun sayılmaz
    extra = set(cur["folders"]) - set(ref["folders"])

    # Sorun varsa listele (en çok 50) ve hata koduyla çık; yoksa onay ver
    if problems:
        print(f"\n{len(problems)} sorun bulundu:")
        for p in problems[:50]:
            print("  " + p)
        if len(problems) > 50:
            print(f"  ... ve {len(problems) - 50} sorun daha")
        sys.exit(1)
    print("Veri seti referansla aynı.")
    if extra:
        print(f"(Bilgi: sende manifest'te olmayan {len(extra)} ek klasör var, sorun değil.)")


if __name__ == "__main__":
    main()
