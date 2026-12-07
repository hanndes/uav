"""
YOLOE + DINOv2 doğrulayıcı: YOLOE adayları bulur, DINOv2 aralarından hedefe en çok benzeyeni seçer.

eval_vp.py'den farkı yalnız SEÇİM adımı:
  eval_vp.py  : her karede YOLOE'nin en yüksek güvenli adayı (top-1)
  eval_dino.py: her karede YOLOE'nin TÜM adayları DINOv2 ile referansa benzetilir, en benzeyeni seçilir
Veri okuma, görsel istem, metrikler ve sonuç tablosunun sütunları eval_vp.py ile birebir aynıdır
(ortak fonksiyonlar oradan alınır), bu yüzden iki script'in sonuçları doğrudan karşılaştırılabilir.

- Takip yok: hareket kapısı / EMA (prototip güncelleme) yok, her kare bağımsız.
- Her zaman bir aday seçilir (eşik yok). Bu yüzden Success en fazla YOLOE'nin Recall'u kadar olabilir.

Seçim kuralı (--select):
  dino   : yalnız DINO benzerliği; en benzeyen aday seçilir (varsayılan, ilk deneydeki davranış)
  fusion : YOLOE güveni ve DINO benzerliği birlikte: puan = w*güven + (1-w)*benzerlik (--w, varsayılan 0.5).
           İkisi farklı ölçeklerde olduğu için her karede adaylar arasında 0-1'e ölçeklenir (min-max).
  gate   : YOLOE emin ise (en iyi iki adayın güven farkı >= --gate) YOLOE'nin seçimi; değilse DINO'ya sorulur.
           DINO yalnız kararsız karelerde çalıştığı için daha hızlıdır.
- Latency = YOLOE + DINO (karedeki tüm adayların gömmesi). Referansın gömmesi döngüden önce bir kez hesaplanır.
- DINOv2 ilk kullanımda torch.hub ile internetten indirilir (~90 MB ViT-S, ~350 MB ViT-B).

Örnekler:
  python3 eval_dino.py --model yoloe-26s-seg.pt --verifier dinov2_vits14 --tester "Ad Soyad" --out results_dino_uav123.tsv
  python3 eval_dino.py --dataset dronedet --model yoloe-26m-seg.pt --verifier dinov2_vitb14 --tester "Ad Soyad" --out results_dino_dronedet.tsv
"""
import argparse
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import eval_vp as ev


class DinoVerifier:
    """DINOv2: bir görüntü kırpıntısını sayı vektörüne (gömme) çevirir. İki kırpıntının
    vektörleri benziyorsa aynı nesne sayılır."""

    def __init__(self, name, device):
        self.name = name
        self.device = device
        # Hazır eğitilmiş DINOv2 modelini internetten (torch.hub) indirir
        self.model = torch.hub.load("facebookresearch/dinov2", name).to(device).eval()
        # ImageNet normalizasyon değerleri (model bu değerlerle eğitildi)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.params_m = sum(p.numel() for p in self.model.parameters()) / 1e6
        self.gflops = self._gflops()

    def _gflops(self):
        # Bir kırpıntı (224x224) için işlem yükü (GFLOPs). Hesaplanamazsa NaN.
        try:
            from thop import profile  # ultralytics ile birlikte gelir; MAC sayar -> x2
            x = torch.zeros(1, 3, 224, 224, device=self.device)
            macs, _ = profile(self.model, inputs=(x,), verbose=False)
            return 2 * macs / 1e9
        except Exception:
            return float("nan")

    @torch.no_grad()
    def embed(self, img, boxes, flip_aug=False):
        """img: PIL, boxes: [[x1,y1,x2,y2], ...] -> (N, D), uzunluğu 1'e getirilmiş"""
        W, H = img.size
        crops = []
        for b in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            # Kutuyu görüntü sınırları içinde tut, en az 1 piksel bırak
            x1, y1 = max(0, min(x1, W - 1)), max(0, min(y1, H - 1))
            x2, y2 = min(W, max(x2, x1 + 1)), min(H, max(y2, y1 + 1))
            # Kırpıp modelin girdi boyutuna (224x224) getir
            c = img.crop((x1, y1, x2, y2)).convert("RGB").resize((224, 224), Image.BICUBIC)
            crops.append(torch.from_numpy(np.asarray(c, dtype=np.float32) / 255.0).permute(2, 0, 1))
        x = (torch.stack(crops).to(self.device) - self.mean) / self.std
        f = self.model(x)
        if flip_aug:
            # Yatay çevrilmiş halin gömmesiyle ortala: hedefin yönüne daha az duyarlı olur
            f = (f + self.model(torch.flip(x, dims=[3]))) / 2
        # Uzunluk 1: iki vektörün çarpımı doğrudan kosinüs benzerliği olur
        return F.normalize(f, dim=-1)


def minmax(x):
    """Bir karedeki puanları 0-1'e ölçekler (tek aday ya da hepsi eşitse hepsi 1)."""
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.ones_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


def select(args, verifier, proto, img, cands, confs):
    """Adaylar arasından seçim. Döndürür: (seçilen indeks, kayda yazılacak puan)."""
    if args.select == "gate":
        order = np.argsort(-confs)
        margin = confs[order[0]] - (confs[order[1]] if len(order) > 1 else 0.0)
        if margin >= args.gate:  # YOLOE emin: DINO'ya sormadan onun seçimi
            return int(order[0]), float(confs[order[0]])
    sims = (verifier.embed(img, cands) @ proto).cpu().numpy()
    if args.select == "fusion":
        score = args.w * minmax(confs) + (1 - args.w) * minmax(sims)
        k = int(np.argmax(score))
        return k, float(score[k])
    k = int(np.argmax(sims))  # "dino" ve kararsız "gate" kareleri: en benzeyen
    return k, float(sims[k])


def run_seq(args, seq, yoloe, verifier, device, tag_args):
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    reader, gts = ev.load_seq(args, seq)
    first = next(i for i, g in enumerate(gts) if g is not None)  # hedefin göründüğü ilk kare
    ref_img, ref_box = reader.get(first), gts[first]
    writer = None
    want_video = (not args.no_video) and (args.save_video or ev.seq_base(seq) in ev.VIDEO_SEQS)
    frame_log = []

    # DINO prototipi: referans kırpıntı + yatay çevirme ortalaması (bir kez, süre ölçümü dışında)
    proto = verifier.embed(ref_img, [ref_box], flip_aug=True)[0]

    # YOLOE görsel istem (eval_vp.py ile aynı)
    vp = dict(bboxes=np.array([ref_box], dtype=np.float32), cls=np.array([0]))
    yoloe.predict(ref_img, refer_image=ref_img, visual_prompts=vp,
                  predictor=YOLOEVPSegPredictor, conf=args.conf, imgsz=args.imgsz,
                  device=device, verbose=False)

    rows, lat, peak = [], [], 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for i in range(first + 1, len(reader)):
        try:
            img = reader.get(i)
        except IndexError:
            break
        ev.sync(device); t0 = time.perf_counter()

        # 1) YOLOE: bu karedeki tüm adaylar
        r = yoloe.predict(img, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
        cands = r.boxes.xyxy.cpu().numpy().tolist() if r.boxes is not None else []
        confs = np.array(r.boxes.conf.cpu().numpy().tolist() if r.boxes is not None else [])

        # 2) Seçim (--select). Aday yoksa "emin değilim".
        sel, sim = None, None
        if cands:
            k, sim = select(args, verifier, proto, img, cands, confs)
            sel = cands[k]

        ev.sync(device)
        lat.append((time.perf_counter() - t0) * 1000)
        peak = max(peak, ev.mem_now_mb(device))

        # --- Değerlendirme (eval_vp.py ile aynı) ---
        gt = gts[i]
        if want_video:
            writer = ev.draw_frame(writer, tag_args, seq, img, cands, sel, gt)
        if gt is None:
            frame_log.append((i + 1, "hedef_yok", None, sim, len(cands), None, lat[-1]))
            continue
        hit = any(ev.iou(b, gt) >= 0.5 for b in cands)
        if sel is None:
            rows.append(("unsure", 0.0, hit, len(cands)))
            frame_log.append((i + 1, "emin_degil", 0.0, None, len(cands), hit, lat[-1]))
        else:
            v = ev.iou(sel, gt)
            st = "correct" if v >= 0.5 else "wrong"
            rows.append((st, v, hit, len(cands)))
            frame_log.append((i + 1, "dogru" if st == "correct" else "yanlis", v, sim,
                              len(cands), hit, lat[-1]))

    if writer is not None:
        writer.release()
    # Kare kare kayıt: results_frames/<model>_<dino>/<sekans>.tsv ("guven" sütunu = DINO benzerliği)
    ev.write_frame_log(tag_args, seq, frame_log)
    return ev.summarize(rows, lat, peak, args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="uav123", choices=["uav123", "dronedet"])
    ap.add_argument("--root", default=None, help="Veri seti klasörü. Verilmezse DATA_ROOT altındaki varsayılan")
    ap.add_argument("--seqs", nargs="+", default=None, help="Verilmezse tüm sekanslar")
    ap.add_argument("--model", default="yoloe-26s-seg.pt")
    ap.add_argument("--verifier", default="dinov2_vits14",
                    help="torch.hub DINOv2 adı: dinov2_vits14 (küçük), dinov2_vitb14 (orta), dinov2_vitl14 (büyük)")
    ap.add_argument("--select", default="dino", choices=["dino", "fusion", "gate"],
                    help="Seçim kuralı: dino (yalnız benzerlik), fusion (güven+benzerlik), gate (YOLOE kararsızsa DINO)")
    ap.add_argument("--w", type=float, default=0.5, help="fusion: YOLOE güveninin ağırlığı (0-1)")
    ap.add_argument("--gate", type=float, default=0.2,
                    help="gate: en iyi iki adayın YOLOE güven farkı bu değerden azsa DINO'ya sorulur")
    ap.add_argument("--tester", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save_video", action="store_true")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--out", default="results_dino.tsv")
    args = ap.parse_args()
    # eval_vp.load_seq'in beklediği ama burada kullanılmayan alanlar
    args.modality, args.init_box = "visible", None

    # Veri klasörü ve sekanslar (eval_vp.py ile aynı kurallar)
    if args.root is None:
        dr = os.environ.get("DATA_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "uav_data")
        args.root = os.path.join(dr, "UAV123_10fps" if args.dataset == "uav123" else "drone_detection_dataset")
    if args.dataset == "uav123":
        ev.ensure_unzipped(os.path.dirname(args.root))
    if not os.path.isdir(args.root):
        ap.error(f"Veri klasörü yok: {args.root}")
    if not args.seqs:
        if args.dataset == "uav123":
            d = os.path.join(args.root, "data_seq", "UAV123_10fps")
            d = d if os.path.isdir(d) else args.root
            args.seqs = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))
        else:
            args.seqs = sorted(os.path.basename(m)[:-len("_LABELS.mat")] for m in
                               ev.glob(os.path.join(args.root, "**", "*_LABELS.mat"), recursive=True))
            args.seqs = [q for q in args.seqs if q not in ev.DD_MULTI]
        print(f"{len(args.seqs)} sekans bulundu: {' '.join(args.seqs)}")
    if args.dataset == "uav123":
        args.seqs = [f"{q}:{ev.FRAME_LIMITS[q]}" if (":" not in q and q in ev.FRAME_LIMITS) else q
                     for q in args.seqs]
    ds_name = "UAV123_10fps" if args.dataset == "uav123" else "Drone Detection Dataset"

    device = ev.get_device(args.device)
    hw = f"{ev.hw_name(device)} / {args.imgsz}x{args.imgsz}"
    ref_ms = ev.load_ref_ms(hw)  # YOLOv8n referansı (eval_vp.py'nin ölçtüğü); yoksa oran sütunu boş kalır
    if ref_ms is None:
        print("Uyarı: ref_ms.json'da bu donanım için YOLOv8n referansı yok, hız oranı boş kalacak "
              "(önce eval_vp.py ile bir koşu yap).")

    # Modeller: YOLOE (aday üretici) + DINOv2 (seçici)
    from ultralytics import YOLOE
    yoloe = YOLOE(args.model)
    y_gf, y_p = ev.model_cost(yoloe.model, args.imgsz)
    verifier = DinoVerifier(args.verifier, device)

    stem = os.path.splitext(os.path.basename(args.model))[0]
    rule = {"dino": "en benzer", "fusion": f"birleşik w={args.w}", "gate": f"kararsızsa DINO gate={args.gate}"}
    name = f"{stem} (vp) + {args.verifier} ({rule[args.select]})"
    settings = f"conf={args.conf} imgsz={args.imgsz} verifier={args.verifier}"
    if args.select == "fusion":
        settings += f" select=fusion w={args.w}"
    elif args.select == "gate":
        settings += f" select=gate gate={args.gate}"
    # Kare kare kayıt ve videolar eval_vp.py'ninkilerin üzerine yazmasın diye ayrı ad: <model>_<dino>
    tag_args = SimpleNamespace(**vars(args))
    suffix = "" if args.select == "dino" else f"_{args.select}"  # dino: ilk deneyle aynı klasör adı
    tag_args.model = f"{stem}_{args.verifier}{suffix}.pt"

    def cost(avg_cand):
        # İşlem yükü: YOLOE + (ortalama aday sayısı x DINO bir kırpıntı)
        return (f"{ev.fmt(y_gf)} + {ev.fmt(avg_cand)}x{ev.fmt(verifier.gflops)} GFLOPs / "
                f"{ev.fmt(y_p)}M + {ev.fmt(verifier.params_m)}M")

    def row(label, m):
        return [args.tester, name, f"{ds_name} / {label}", hw,
                ev.fmt(m["miou"]), ev.fmt(m["success"]), ev.fmt(m["precision"]), ev.fmt(m["recall"]),
                ev.fmt(m["lat_mean"]), ev.fmt(1000 / m["lat_mean"]),
                f"{ev.fmt(ref_ms / m['lat_mean'], 2)}x" if ref_ms else "",
                ev.fmt(m["peak"], 0), cost(m["avg_cand"]), "",
                ev.fmt(m["wrong"]), ev.fmt(m["unsure"]), ev.fmt(m["avg_cand"]), ev.fmt(m["lat_med"]), settings]

    all_m = []
    for seq in args.seqs:
        try:
            m = run_seq(args, seq, yoloe, verifier, device, tag_args)
        except FileNotFoundError as e:
            print(f"ATLANDI: {e}")
            continue
        ev.write_row(args.out, row(seq, m))
        print(f"{seq}: doğru {m['success']:.1f}%  yanlış {m['wrong']:.1f}%  "
              f"emin değil {m['unsure']:.1f}%  recall {m['recall']:.1f}%  {m['lat_mean']:.1f} ms")
        all_m.append(m)

    if len(all_m) > 1:
        keys = ["miou", "success", "precision", "recall", "wrong", "unsure", "avg_cand", "lat_mean", "lat_med"]
        avg = {k: float(np.nanmean([x[k] for x in all_m])) for k in keys}
        avg["peak"] = max(x["peak"] for x in all_m)
        ev.write_row(args.out, row(f"ORTALAMA ({len(all_m)} sekans)", avg))
        print(f"ORTALAMA ({len(all_m)} sekans): mIoU {avg['miou']:.1f}%  doğru {avg['success']:.1f}%  "
              f"recall {avg['recall']:.1f}%  {avg['lat_mean']:.1f} ms")


if __name__ == "__main__":
    main()
