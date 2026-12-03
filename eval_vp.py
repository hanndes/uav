"""
YOLOE (görsel istem, visual prompt) tespit modelleri için ortak değerlendirme script'i.
Her karede YOLOE'nin en yüksek güvenli adayı seçilir ve gerçek kutuyla karşılaştırılır
(takip, doğrulayıcı ya da hareket kapısı yok: yalnız tespit).
Çıktı: ekip tablosunun sütun sırasıyla results.tsv'ye sekans başına bir satır
(TSV + virgüllü ondalık: Google Sheets'e doğrudan yapıştırılabilir).

Veri: proje içindeki uav_data/ klasörü (Drive'dan). Başka yerdeyse DATA_ROOT ile yolunu ver.
      İçindeki UAV123_secili_14.zip ilk çalıştırmada otomatik açılır.
Hız oranı: YOLOv8n bu makinede ilk çalıştırmada bir kez otomatik ölçülür, ref_ms.json'a kaydedilir.

Örnekler:
  # UAV123
  python3 eval_vp.py --model yoloe-v8s-seg.pt --seqs car7 car4 --tester "Ad Soyad"
  # 14 sekansın hepsi (--seqs verilmezse)
  python3 eval_vp.py --model yoloe-v8s-seg.pt --tester "Ad Soyad"
  # Drone Detection Dataset (8 videodan tek hedefli 6'sı, etiketli)
  python3 eval_vp.py --dataset dronedet --model yoloe-v8s-seg.pt --tester "Ad Soyad" --out results_dronedet.tsv
  # Anotasyonsuz video: yalnız FPS + çıktı videosu (yol DATA_ROOT'a göre)
  python3 eval_vp.py --dataset video --seqs drone_detection_dataset/Video_V/V_DRONE_047.mp4 --init_box 600,300,80,60 \
      --save_video --tester "Ad Soyad"
  # YOLOv8n referansını elle yeniden ölç (normalde gerekmez, otomatik):
  python3 eval_vp.py --bench_yolov8n --seqs car7 --tester "Ad Soyad"

Desteklenen yapılar:
  uav123 : <root>/data_seq/UAV123_10fps/<seq>/*.jpg + <root>/anno/UAV123_10fps/<seq>.txt
           ya da <root>/<seq>/*.jpg + <root>/<seq>/groundtruth.txt
  dronedet: <root>/Video_V|Video_IR/<seq>.mp4 + <seq>_LABELS.mat  (MATLAB groundTruth, kare başına kutu)
  antiuav: <root>/**/<seq>/visible.mp4 + visible.json  {"exist": [...], "gt_rect": [[x,y,w,h], ...]}
           (Anti-UAV-RGBT şu anki veri paketinde yok; kod desteği duruyor)
  video  : <root>/<dosya>.mp4  (anotasyon yok, --init_box ile başlangıç kutusu)
"""
import argparse
import csv
import os
import platform
import time
from glob import glob

import numpy as np
import torch
from PIL import Image

# ----------------------------------------------------------------------------- yardımcılar

# ----------------------------------------------------------------------------- deney ayarları
# Sekans başına kare sınırı: bu sekanslar yalnız ilk N karesiyle koşar (otomatik ya da "--seqs boat9" ile).
# Başka bir sınır için elle "--seqs boat9:150" yazabilirsin.
FRAME_LIMITS = {"boat9": 90}

# Video kaydedilecek sekanslar (kutulu çıktı videosu, videos/ klasörüne). Zorlanılan sekanslar seçildi.
# --save_video tüm sekansları kaydeder, --no_video hiçbirini.
VIDEO_SEQS = {"car12", "car1_s", "person13", "boat9"}

# Kare kare sonuç dosyalarının klasörü: results_frames/<model>/<sekans>.tsv
FRAMES_DIR = "results_frames"


def seq_base(seq):
    """'boat9:90' -> 'boat9', 'drone_detection_dataset/Video_V/x.mp4' -> 'x'"""
    return os.path.splitext(os.path.basename(seq.split(":")[0]))[0]


def seq_file_name(seq):
    """Dosya adı için: 'boat9:90' -> 'boat9_ilk90' (':' dosya adında sorun çıkarır)"""
    return seq_base(seq) + (f"_ilk{seq.split(':')[1]}" if ":" in seq else "")


def ensure_unzipped(data_root):
    """Veri klasöründe UAV123_10fps yoksa ama UAV123_secili_*.zip varsa otomatik açar."""
    import zipfile
    if os.path.isdir(os.path.join(data_root, "UAV123_10fps")):
        return
    zips = sorted(glob(os.path.join(data_root, "UAV123_secili_*.zip")))
    if not zips:
        return
    print(f"{os.path.basename(zips[0])} açılıyor (yalnız ilk seferde, biraz sürer)...")
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(data_root)


def get_device(pref):
    # Hangi donanımda çalışacağını seçer: elle verilmediyse sırayla NVIDIA GPU (cuda),
    # Apple GPU (mps), yoksa işlemci (cpu).
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    # GPU işlemleri asenkron çalışır; süre ölçmeden önce bitmesini bekleriz, yoksa ölçüm yanlış çıkar.
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def mem_now_mb(device):
    # O ana kadarki en yüksek GPU bellek kullanımı (MB). CPU'da ölçülemez, NaN döner.
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return float("nan")


def hw_name(device):
    # Sonuç tablosuna yazılacak donanım adı.
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    if device == "mps":
        return f"Apple {platform.processor() or 'Silicon'} (MPS)"
    return platform.processor() or "CPU"


def iou(a, b):
    """a, b: [x1,y1,x2,y2]  ->  IoU = kesişim alanı / birleşim alanı (0..1)"""
    # Kesişim dikdörtgeninin köşeleri
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)  # kutular kesişmiyorsa 0
    # Birleşim = iki alanın toplamı - kesişim
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class ImageFolderReader:
    """Kare klasörü (jpg/png) -> PIL"""
    def __init__(self, paths):
        self.paths = paths  # sıralı kare dosya yolları

    def __len__(self):
        return len(self.paths)

    def get(self, i):
        # i. kareyi diskten okuyup RGB'ye çevirir
        return Image.open(self.paths[i]).convert("RGB")


class VideoReader:
    """Video dosyası -> PIL. Yalnız artan sırayla okunur (bellekte tutulmaz)."""
    def __init__(self, path):
        import cv2
        self.cv2, self.path = cv2, path
        self.cap = cv2.VideoCapture(path)  # OpenCV ile videoyu aç
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Video açılamadı: {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))  # toplam kare sayısı
        self.pos = -1      # en son okunan kare numarası
        self.last = None   # en son okunan kare (BGR)

    def __len__(self):
        return self.n

    def get(self, i):
        if i < self.pos:  # geri sarma
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, i)
            self.pos = i - 1
        # İstenen kareye gelene kadar kare kare oku (video rastgele erişimle yavaştır)
        while self.pos < i:
            ok, fr = self.cap.read()
            if not ok:
                raise IndexError(f"{self.path}: kare {i} okunamadı")
            self.pos += 1
            self.last = fr
        # OpenCV BGR verir, modeller RGB bekler
        return Image.fromarray(self.cv2.cvtColor(self.last, self.cv2.COLOR_BGR2RGB))


def xywh_to_xyxy(v):
    # Anotasyonlar [x, y, genişlik, yükseklik] biçiminde; modeller [x1,y1,x2,y2] kullanır.
    # Geçersiz / NaN / sıfır boyutlu kutu = hedef kadrajda yok -> None.
    if v is None or len(v) != 4 or any(np.isnan(v)) or v[2] <= 0 or v[3] <= 0:
        return None
    x, y, w, h = v
    return [x, y, x + w, y + h]


def read_txt_gt(path):
    # UAV123 anotasyon dosyası: her satır bir kare, "x,y,w,h" (hedef yoksa NaN)
    gts = []
    with open(path) as f:
        for line in f:
            s = line.strip().replace(" ", ",").replace("\t", ",")
            v = [float(x) for x in s.split(",") if x != ""]
            gts.append(xywh_to_xyxy(v))
    return gts


def load_uav123(root, seq):
    """UAV123 resmi yapısı ya da kare klasörü + groundtruth.txt"""
    cands = [
        (os.path.join(root, "data_seq", "UAV123_10fps", seq),
         os.path.join(root, "anno", "UAV123_10fps", f"{seq}.txt")),
        (os.path.join(root, seq), os.path.join(root, "anno", f"{seq}.txt")),
        (os.path.join(root, seq), os.path.join(root, seq, "groundtruth.txt")),
    ]
    # Üç olası klasör düzenini sırayla dener, ilk bulunanı kullanır
    for fdir, anno in cands:
        frames = sorted(glob(os.path.join(fdir, "*.jpg")) + glob(os.path.join(fdir, "*.png")))
        if frames and os.path.exists(anno):
            gts = read_txt_gt(anno)
            n = min(len(frames), len(gts))  # kare ve anotasyon sayısı farklıysa kısa olana eşitle
            return ImageFolderReader(frames[:n]), gts[:n]
    raise FileNotFoundError(f"{seq}: UAV123 kareleri/anotasyonu bulunamadı ({root})")


def load_antiuav(root, seq, modality="visible"):
    """Anti-UAV (RGBT) yapısı: <...>/<seq>/visible.mp4 + visible.json {exist, gt_rect}"""
    import json
    # Sekans klasörünü bul (alt klasörlerde de arar)
    hits = glob(os.path.join(root, "**", seq, f"{modality}.json"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{seq}: {modality}.json bulunamadı ({root})")
    sdir = os.path.dirname(hits[0])
    with open(hits[0]) as f:
        ann = json.load(f)
    rects = ann.get("gt_rect", [])                # kare başına hedef kutusu
    exist = ann.get("exist", [1] * len(rects))    # 1 = hedef kadrajda, 0 = yok
    gts = [xywh_to_xyxy(r) if (e and r) else None for r, e in zip(rects, exist)]
    vid = glob(os.path.join(sdir, f"{modality}.*"))
    vid = [v for v in vid if not v.endswith(".json")]
    if vid:
        reader = VideoReader(vid[0])
    else:  # kareler klasör halinde açılmışsa
        frames = sorted(glob(os.path.join(sdir, modality, "*.jpg")))
        if not frames:
            raise FileNotFoundError(f"{seq}: {modality} videosu/kareleri yok ({sdir})")
        reader = ImageFolderReader(frames)
    n = min(len(reader), len(gts))  # kare ve anotasyon sayısını eşitle
    if isinstance(reader, ImageFolderReader):
        reader.paths = reader.paths[:n]
    else:
        reader.n = n
    return reader, gts[:n]


def load_video(root, seq, init_box):
    """Anotasyonsuz video: yalnız ilk kare kutusu (--init_box) verilir, metrik yok, FPS var."""
    path = seq if os.path.isabs(seq) else os.path.join(root, seq)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Video yok: {path}")
    if init_box is None:
        raise ValueError("Video için --init_box x,y,w,h gerekli")
    reader = VideoReader(path)
    gts = [None] * len(reader)           # anotasyon yok, hiçbir kare için GT bilinmiyor
    gts[0] = xywh_to_xyxy(init_box)      # yalnız ilk kare: hedefi tanıtmak için elle verilen kutu
    return reader, gts


# drone_detection_dataset: birden fazla hedefli (kuş sürüsü) videolar; tek hedef değerlendirmesine uymaz,
# --seqs verilmezse atlanır. Elle verilirse her karede ilk kutu kullanılır.
DD_MULTI = {"IR_BIRD_018", "V_BIRD_005"}


def read_mat_labels(path):
    """MATLAB groundTruth (.mat, Computer Vision Toolbox) -> kare başına kutu listesi [[x,y,w,h], ...] ya da None.
    Nesne MCOS olarak saklandığı için scipy düz okuyamaz; gömülü __function_workspace__ bloğu ayrıca açılır."""
    import io
    import scipy.io as sio
    from scipy.io.matlab._mio5 import MatFile5Reader
    ws = sio.loadmat(path)["__function_workspace__"].tobytes()
    r = MatFile5Reader(io.BytesIO(ws), struct_as_record=True, squeeze_me=False)
    r.mat_stream.seek(8)  # gömülü blok 128 baytlık MAT başlığı olmadan başlar
    r.byte_order = "<"
    r.initialize_read()
    hdr, _ = r.read_var_header()
    objs = r.read_var_array(hdr, process=True)["MCOS"].ravel()[0]["arr"].ravel()[0].ravel()
    gt = next(o for o in objs if isinstance(o, np.ndarray) and o.dtype.names
              and "LabelData" in o.dtype.names)[0, 0]
    rows = gt["LabelData"].ravel()  # kare başına bir satır; ilk alan zaman, sonrakiler sınıflar
    boxes = []
    for row in rows:
        b = [row[c] for c in rows.dtype.names[1:] if row[c].size]  # o karede dolu olan sınıf sütunu
        boxes.append(b[0].reshape(-1, 4).tolist() if b else None)
    return boxes


def load_dronedet(root, seq):
    """drone_detection_dataset: <root>/Video_*/<seq>.mp4 + <seq>_LABELS.mat (kare başına gerçek kutu)."""
    hits = glob(os.path.join(root, "**", f"{seq}.mp4"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{seq}.mp4 bulunamadı ({root})")
    mat = hits[0][:-4] + "_LABELS.mat"
    if not os.path.exists(mat):
        raise FileNotFoundError(f"{seq}: etiket dosyası yok ({mat})")
    boxes = read_mat_labels(mat)
    if any(b and len(b) > 1 for b in boxes):
        print(f"UYARI: {seq} birden fazla hedef içeriyor, her karede ilk kutu kullanılıyor (tutarlı olmayabilir)")
    reader = VideoReader(hits[0])
    n = min(len(reader), len(boxes))  # kare ve etiket sayısını eşitle
    reader.n = n
    return reader, [xywh_to_xyxy(b[0]) if b else None for b in boxes[:n]]


def load_seq(args, seq):
    # Seçilen veri setine göre uygun yükleyiciyi çağırır. Her biri (kare okuyucu, GT kutu listesi) döndürür.
    # "ad:N" -> yalnızca ilk N kare (yalnız uav123 için; ör. boat9:100)
    if args.dataset == "uav123" and ":" in seq:
        name, n = seq.rsplit(":", 1)
        reader, gts = load_uav123(args.root, name)
        n = int(n)
        reader.paths = reader.paths[:n]
        return reader, gts[:n]
    if args.dataset == "uav123":
        return load_uav123(args.root, seq)
    if args.dataset == "antiuav":
        return load_antiuav(args.root, seq, args.modality)
    if args.dataset == "video":
        return load_video(args.root, seq, args.init_box)
    if args.dataset == "dronedet":
        return load_dronedet(args.root, seq)
    raise ValueError(args.dataset)


def fmt(x, nd=1):
    """Türkçe Sheets için virgüllü ondalık."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{x:.{nd}f}".replace(".", ",")

# ----------------------------------------------------------------------------- tek sekans

def run_seq(args, seq, yoloe, device):
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    reader, gts = load_seq(args, seq)
    # Hedefin göründüğü ilk kare: hedefi bu kareden öğreniyoruz
    first = next(i for i, g in enumerate(gts) if g is not None)
    ref_img = reader.get(first)
    ref_box = gts[first]
    writer = None  # çıktı videosu yazıcısı
    # Bu sekans için video kaydedilsin mi?
    want_video = (not args.no_video) and (args.save_video or seq_base(seq) in VIDEO_SEQS)
    frame_log = []  # kare kare kayıt: (kare, durum, iou, güven, aday sayısı, hedef adaylarda mı, süre ms)

    # YOLOE görsel istem: ilk çağrıda VPE hesaplanır ve modele yazılır (cache_vpe)
    vp = dict(bboxes=np.array([ref_box], dtype=np.float32), cls=np.array([0]))
    yoloe.predict(ref_img, refer_image=ref_img, visual_prompts=vp,
                  predictor=YOLOEVPSegPredictor, conf=args.conf, imgsz=args.imgsz,
                  device=device, verbose=False)

    rows = []  # kare başına: (durum, iou_sel, recall_hit, n_cand)
    lat = []      # kare başına süre (ms)
    peak = 0.0    # en yüksek bellek kullanımı
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # İlk karedeki hedef modele tanıtıldı; değerlendirme bir sonraki kareden başlar
    for i in range(first + 1, len(reader)):
        try:
            img = reader.get(i)
        except IndexError:
            break
        sync(device); t0 = time.perf_counter()  # süre ölçümü başlıyor

        # 1) YOLOE: bu karedeki tüm adayları bul (hedefe benzeyen nesneler)
        r = yoloe.predict(img, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
        cands = r.boxes.xyxy.cpu().numpy().tolist() if r.boxes is not None else []
        confs = r.boxes.conf.cpu().numpy().tolist() if r.boxes is not None else []

        # 2) Seçim: en yüksek güvenli aday (top-1). Aday yoksa "emin değilim".
        k = int(np.argmax(confs)) if cands else None
        sel = cands[k] if cands else None
        sel_conf = confs[k] if cands else None

        sync(device)  # süre ölçümü bitti
        lat.append((time.perf_counter() - t0) * 1000)
        peak = max(peak, mem_now_mb(device))

        # --- Değerlendirme: seçimi gerçek kutu (GT) ile karşılaştır ---
        gt = gts[i]
        if want_video:
            writer = draw_frame(writer, args, seq, img, cands, sel, gt)
        if gt is None:  # hedef kadrajda yok: metriklere girmez (kare kare kayıtta "hedef_yok")
            frame_log.append((i + 1, "hedef_yok", None, sel_conf, len(cands), None, lat[-1]))
            continue
        hit = any(iou(b, gt) >= 0.5 for b in cands)  # hedef adaylar arasında var mıydı (recall için)
        if sel is None:
            rows.append(("unsure", 0.0, hit, len(cands)))
            frame_log.append((i + 1, "emin_degil", 0.0, None, len(cands), hit, lat[-1]))
        else:
            v = iou(sel, gt)
            st = "correct" if v >= 0.5 else "wrong"
            rows.append((st, v, hit, len(cands)))
            frame_log.append((i + 1, "dogru" if st == "correct" else "yanlis", v, sel_conf,
                              len(cands), hit, lat[-1]))

    if writer is not None:
        writer.release()
    write_frame_log(args, seq, frame_log)
    return summarize(rows, lat, peak, args)


def write_frame_log(args, seq, frame_log):
    """Kare kare sonucu results_frames/<model>/<sekans>.tsv dosyasına yazar (her koşuda üzerine yazar).
    Sütunlar: kare (1'den başlar; 000001.jpg = kare 1), durum (dogru / yanlis / emin_degil / hedef_yok),
    iou, guven (seçilen adayın güveni), aday_sayisi, hedef_adaylarda (recall için), sure_ms."""
    tag = os.path.splitext(os.path.basename(args.model))[0]
    d = os.path.join(FRAMES_DIR, tag)
    os.makedirs(d, exist_ok=True)
    f3 = lambda x: "" if x is None else f"{x:.3f}".replace(".", ",")
    with open(os.path.join(d, f"{seq_file_name(seq)}.tsv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow(["kare", "durum", "iou", "guven", "aday_sayisi", "hedef_adaylarda", "sure_ms"])
        for kare, durum, v, c, n, hit, ms in frame_log:
            wr.writerow([kare, durum, f3(v), f3(c), n,
                         "" if hit is None else ("evet" if hit else "hayir"), f3(ms)])


def draw_frame(writer, args, seq, img, cands, sel, gt):
    """Gri=aday, yeşil=GT, sarı=doğru seçim, kırmızı=yanlış seçim, mavi=seçim (GT yoksa)"""
    # Kareyi kutularla çizip çıktı videosuna ekler. İlk çağrıda videoyu açar.
    import cv2
    fr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    if writer is None:
        os.makedirs("videos", exist_ok=True)
        tag = os.path.splitext(os.path.basename(args.model))[0]
        path = os.path.join("videos", f"{seq_file_name(seq)}_{tag}.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                 (fr.shape[1], fr.shape[0]))
    box = lambda b, c, t: cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, t)
    for b in cands:
        box(b, (160, 160, 160), 1)
    if gt is not None:
        box(gt, (0, 200, 0), 2)
    if sel is not None:
        col = (255, 120, 0) if gt is None else ((0, 220, 255) if iou(sel, gt) >= 0.5 else (0, 0, 255))
        box(sel, col, 2)
    writer.write(fr)
    return writer


def summarize(rows, lat, peak, args):
    # Kare kare sonuçlardan sekansın özet metriklerini hesaplar.
    n = len(rows)  # değerlendirilen kare sayısı (hedefin göründüğü kareler)
    st = [r[0] for r in rows]
    c, w, u = st.count("correct"), st.count("wrong"), st.count("unsure")

    # İlk kareler model ısınması yüzünden yavaştır, ortalamaya katılmaz
    lat_eff = lat[args.warmup:] if len(lat) > args.warmup else lat
    return dict(
        n=n,
        miou=100 * np.mean([r[1] for r in rows]) if n else float("nan"),
        success=100 * c / n if n else float("nan"),
        precision=100 * c / (c + w) if (c + w) else float("nan"),
        recall=100 * np.mean([r[2] for r in rows]) if n else float("nan"),
        wrong=100 * w / n if n else float("nan"),
        unsure=100 * u / n if n else float("nan"),
        avg_cand=float(np.mean([r[3] for r in rows])) if n else float("nan"),
        lat_mean=float(np.mean(lat_eff)),
        lat_med=float(np.median(lat_eff)),
        peak=peak,
    )

# ----------------------------------------------------------------------------- YOLOv8n referansı

def model_cost(net, imgsz):
    """Modelin işlem yükü (GFLOPs, imgsz girdiyle) ve parametre sayısı (milyon). Hesaplanamazsa NaN."""
    try:
        from ultralytics.utils.torch_utils import get_flops, get_num_params
        return get_flops(net, imgsz), get_num_params(net) / 1e6
    except Exception:
        return float("nan"), float("nan")


REF_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_ms.json")


def load_ref_ms(hw):
    """Bu donanım + girdi boyutu için kaydedilmiş YOLOv8n süresi (yoksa None)."""
    import json
    try:
        with open(REF_FILE, encoding="utf-8") as f:
            return json.load(f).get(hw)
    except (OSError, ValueError):
        return None


def save_ref_ms(hw, ms):
    """YOLOv8n süresini donanım + girdi boyutuna göre ref_ms.json'a yazar (yeniden ölçmek için dosyayı sil)."""
    import json
    try:
        with open(REF_FILE, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    d[hw] = ms
    with open(REF_FILE, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def bench_yolov8n(args, device):
    # YOLOv8n'in bu makinedeki hızını ölçer; diğer modellerin hızı buna oranlanır (makineler arası kıyas için)
    from ultralytics import YOLO
    m = YOLO("yolov8n.pt")
    reader, _ = load_seq(args, args.seqs[0])
    lat = []
    for i in range(min(len(reader), args.warmup + 100)):
        img = reader.get(i)
        sync(device); t0 = time.perf_counter()
        m.predict(img, imgsz=args.imgsz, device=device, verbose=False)
        sync(device); lat.append((time.perf_counter() - t0) * 1000)
    ms = float(np.mean(lat[args.warmup:]))
    gf, pm = model_cost(m.model, args.imgsz)
    return ms, (gf, pm)

# ----------------------------------------------------------------------------- ana

HEADER = ["Testi Yapan", "Model / Varyant", "Test Veri Seti & Sekans", "Donanım & Girdi Boyutu",
          "mIoU (%)", "Success@0.5 (%)", "Precision (%)", "Recall (%)",
          "Latency (ms)", "FPS", "YOLOv8n'e Göre Hız Oranı", "Peak VRAM (MB)", "GFLOPs / Param",
          "Gözlem",
          # ek sütunlar
          "Yanlış (%)", "Emin değilim (%)", "Ort. aday", "Latency medyan (ms)", "Ayarlar"]


def write_row(path, row):
    # Sonuç satırını TSV dosyasına ekler; dosya yoksa önce başlık satırını yazar
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter="\t")
        if new:
            wr.writerow(HEADER)
        wr.writerow(row)


def main():
    # Komut satırı seçenekleri
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="uav123", choices=["uav123", "dronedet", "antiuav", "video"])
    ap.add_argument("--root", default=None,
                    help="Veri seti klasörü. Verilmezse DATA_ROOT altındaki varsayılan klasör")
    ap.add_argument("--seqs", nargs="+", default=None,
                    help="Sekans adları (video modunda dosya adları, ör. tespit_video1.mp4). "
                         "Verilmezse veri seti klasöründeki TÜM sekanslar çalıştırılır")
    ap.add_argument("--modality", default="visible", help="Anti-UAV: visible / infrared")
    ap.add_argument("--init_box", default=None,
                    help="Video modunda ilk kare hedef kutusu: x,y,w,h")
    ap.add_argument("--save_video", action="store_true",
                    help="TÜM sekanslar için videos/ klasörüne kutulu çıktı videosu kaydet "
                         "(varsayılan: yalnız VIDEO_SEQS listesindekiler)")
    ap.add_argument("--no_video", action="store_true", help="Hiçbir sekans için video kaydetme")
    ap.add_argument("--tester", required=True)
    ap.add_argument("--model", default="yoloe-11s-seg.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--ref_ms", type=float, default=None,
                    help="YOLOv8n latency (ms). Verilmezse bir kez otomatik ölçülür ve ref_ms.json'a kaydedilir")
    ap.add_argument("--bench_yolov8n", action="store_true")
    ap.add_argument("--out", default="results.tsv")
    args = ap.parse_args()

    # Veri seti klasörü verilmediyse DATA_ROOT ortam değişkeninden bul
    if args.root is None:
        # DATA_ROOT yoksa projenin içindeki uav_data klasörüne bak
        dr = os.environ.get("DATA_ROOT") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "uav_data")
        args.root = {"uav123": os.path.join(dr, "UAV123_10fps"),
                     "dronedet": os.path.join(dr, "drone_detection_dataset"),
                     "antiuav": os.path.join(dr, "Anti-UAV-RGBT"),
                     "video": dr}[args.dataset]
    # Zip henüz açılmadıysa kendisi açar
    if args.dataset == "uav123":
        ensure_unzipped(os.path.dirname(args.root))
    # Veri klasörü yoksa erken ve anlaşılır hata ver
    if not os.path.isdir(args.root):
        ap.error(f"Veri klasörü yok: {args.root}\n"
                 "DATA_ROOT'u uav_data klasörüne yönlendir ve "
                 "UAV123_secili_14.zip dosyasının o klasörde olduğundan emin ol (README, adım 2).")
    # --seqs verilmediyse klasörde ne varsa hepsini çalıştır (liste yazmaya gerek kalmaz)
    if not args.seqs:
        if args.dataset == "uav123":
            d = os.path.join(args.root, "data_seq", "UAV123_10fps")
            if not os.path.isdir(d):
                d = args.root
            args.seqs = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))
        elif args.dataset == "antiuav":
            args.seqs = sorted({os.path.basename(os.path.dirname(h)) for h in
                                glob(os.path.join(args.root, "**", f"{args.modality}.json"), recursive=True)})
        elif args.dataset == "dronedet":
            # Etiketi olan tüm videolar; çok hedefli olanlar (DD_MULTI) hariç
            args.seqs = sorted(os.path.basename(m)[:-len("_LABELS.mat")] for m in
                               glob(os.path.join(args.root, "**", "*_LABELS.mat"), recursive=True))
            skip = [q for q in args.seqs if q in DD_MULTI]
            args.seqs = [q for q in args.seqs if q not in DD_MULTI]
            if skip:
                print(f"Çok hedefli oldukları için atlandı: {' '.join(skip)}")
        else:
            ap.error("--seqs gerekli (video modunda dosya adı ver)")
        if not args.seqs:
            ap.error(f"{args.root} içinde sekans bulunamadı")
        print(f"{len(args.seqs)} sekans bulundu: {' '.join(args.seqs)}")
    # Kare sınırı listesindeki sekanslara ":N" ekle (ör. boat9 -> boat9:90)
    if args.dataset == "uav123":
        lim = [q for q in args.seqs if ":" not in q and q in FRAME_LIMITS]
        args.seqs = [f"{q}:{FRAME_LIMITS[q]}" if q in lim else q for q in args.seqs]
        for q in lim:
            print(f"{q}: yalnız ilk {FRAME_LIMITS[q]} kare kullanılacak (FRAME_LIMITS)")
    if args.init_box:
        args.init_box = [float(v) for v in args.init_box.split(",")]
    ds_name = {"uav123": "UAV123_10fps", "dronedet": "Drone Detection Dataset",
               "antiuav": f"Anti-UAV-RGBT ({args.modality})",
               "video": "Video (anotasyonsuz)"}[args.dataset]

    device = get_device(args.device)
    hw = f"{hw_name(device)} / {args.imgsz}x{args.imgsz}"

    # Sadece hız referansı isteniyorsa: ölç, satırı yaz, çık
    if args.bench_yolov8n:
        ms, info = bench_yolov8n(args, device)
        write_row(args.out, [args.tester, "YOLOv8n", f"{ds_name} / {args.seqs[0]}", hw,
                             "", "", "", "", fmt(ms), fmt(1000 / ms), "1,00x", "",
                             f"{fmt(info[0])} GFLOPs / {fmt(info[1])}M",
                             "Taban satırı (hız oranı referansı)"] + [""] * 5)
        save_ref_ms(hw, ms)
        print(f"YOLOv8n: {ms:.2f} ms  (ref_ms.json'a kaydedildi, sonraki koşular bunu kullanır)")
        return

    # Hız oranı için YOLOv8n referansı: verilmediyse kayıttan oku, kayıt yoksa bir kez ölç
    if args.ref_ms is None:
        args.ref_ms = load_ref_ms(hw)
        if args.ref_ms is None:
            print("YOLOv8n referans hızı bu makinede ilk kez ölçülüyor (yalnız bir kez)...")
            args.ref_ms, _ = bench_yolov8n(args, device)
            save_ref_ms(hw, args.ref_ms)
            print(f"YOLOv8n: {args.ref_ms:.2f} ms  -> ref_ms.json'a kaydedildi")
        else:
            print(f"YOLOv8n referansı ref_ms.json'dan: {args.ref_ms:.2f} ms")

    # Modeli yükle: YOLOE (görsel istemli tespit)
    from ultralytics import YOLOE
    yoloe = YOLOE(args.model)
    y_gf, y_p = model_cost(yoloe.model, args.imgsz)

    # Sonuç tablosundaki "Model / Varyant" adı
    base = f"{os.path.splitext(os.path.basename(args.model))[0]} (vp)"
    name = base + " tek başına (top-1)"  # her karede en yüksek güvenli aday
    settings = f"conf={args.conf} imgsz={args.imgsz}"

    # Her sekansı sırayla çalıştır ve sonucu tabloya yaz
    all_m = []  # ortalama satırı için sekans sonuçları
    for seq in args.seqs:
        try:
            m = run_seq(args, seq, yoloe, device)
        except FileNotFoundError as e:
            print(f"ATLANDI: {e}")
            continue
        # İşlem yükü: YOLOE'nin GFLOPs ve parametre sayısı (milyon)
        gf_str = f"{fmt(y_gf)} GFLOPs / {fmt(y_p)}M"
        ratio = f"{fmt(args.ref_ms / m['lat_mean'], 2)}x" if args.ref_ms else ""
        note = ""  # Gözlem sütunu: şimdilik boş (yalnız YOLOv8n taban satırında not var)
        write_row(args.out, [
            args.tester, name, f"{ds_name} / {seq}", hw,
            fmt(m["miou"]), fmt(m["success"]), fmt(m["precision"]), fmt(m["recall"]),
            fmt(m["lat_mean"]), fmt(1000 / m["lat_mean"]), ratio,
            fmt(m["peak"], 0), gf_str, note,
            fmt(m["wrong"]), fmt(m["unsure"]), fmt(m["avg_cand"]), fmt(m["lat_med"]), settings,
        ])
        print(f"{seq}: doğru {m['success']:.1f}%  yanlış {m['wrong']:.1f}%  "
              f"emin değil {m['unsure']:.1f}%  recall {m['recall']:.1f}%  {m['lat_mean']:.1f} ms")
        all_m.append(m)

    # Model ortalaması: sekanslar eşit ağırlıkla (kare sayısına bakılmaz); tek sekansta yazılmaz
    if len(all_m) > 1 and args.dataset != "video":  # anotasyonsuz videoda doğruluk ortalaması anlamsız
        avg = lambda k: float(np.nanmean([x[k] for x in all_m]))
        write_row(args.out, [
            args.tester, name, f"{ds_name} / ORTALAMA ({len(all_m)} sekans)", hw,
            fmt(avg("miou")), fmt(avg("success")), fmt(avg("precision")), fmt(avg("recall")),
            fmt(avg("lat_mean")), fmt(1000 / avg("lat_mean")),
            f"{fmt(args.ref_ms / avg('lat_mean'), 2)}x" if args.ref_ms else "",
            fmt(max(x["peak"] for x in all_m), 0), f"{fmt(y_gf)} GFLOPs / {fmt(y_p)}M", "",
            fmt(avg("wrong")), fmt(avg("unsure")), fmt(avg("avg_cand")), fmt(avg("lat_med")), settings,
        ])
        print(f"ORTALAMA ({len(all_m)} sekans): mIoU {avg('miou'):.1f}%  doğru {avg('success'):.1f}%  "
              f"recall {avg('recall'):.1f}%  {avg('lat_mean'):.1f} ms")


if __name__ == "__main__":
    main()
