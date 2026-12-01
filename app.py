import os
import json
import base64
import urllib.parse
import hashlib
from pathlib import Path
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

try:
    from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
except ImportError:
    def psnr(img1, img2, data_range=255):
        mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
        if mse == 0:
            return 100.0
        return float(10.0 * np.log10((float(data_range) ** 2) / mse))

    def ssim(img1, img2, data_range=255, channel_axis=2):
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2
        img1 = img1.astype(float)
        img2 = img2.astype(float)
        mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-10
        )
        return float(np.mean(ssim_map))

# Konfigurasi Path
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR  = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_IMG_DIR = Path(r"c:\Kuliah\SEMESTER 5\Pengolahan Citra Digital\Program\image")
if not DEFAULT_IMG_DIR.is_dir():
    DEFAULT_IMG_DIR = PROJECT_DIR / "image"

# ═════════════════════════════════════════════════════════════════════
#  FUNGSI CORE PCD, STEGANOGRAFI LSB & OPERASI MORFOLOGI
# ═════════════════════════════════════════════════════════════════════

def compute_sha256(data) -> str:
    if isinstance(data, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()
    elif isinstance(data, (bytes, bytearray)):
        return hashlib.sha256(data).hexdigest()
    elif isinstance(data, (str, Path)):
        with open(data, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    return ""

def parse_secret_key(key_raw) -> int:
    """
    Konversi kunci rahasia (angka positif maupun kata sandi teks) menjadi integer non-negatif
    untuk seed PRNG. Jika berupa angka bulat >= 0, nilainya dipertahankan apa adanya.
    """
    s = str(key_raw if key_raw is not None else "").strip()
    if not s:
        return 20260511
    if s.isdigit():
        return int(s)
    return int.from_bytes(hashlib.sha256(s.encode('utf-8')).digest()[:8], 'big')

def resize_host_image(host_rgb: np.ndarray, size_mode: str = '512') -> np.ndarray:
    """Ubah ukuran host sesuai mode: '512' (standar cepat) atau 'original' (jaga rasio, maks 1280px)."""
    if size_mode == 'original':
        h, w = host_rgb.shape[:2]
        max_side = max(h, w)
        if max_side > 1280:
            scale = 1280.0 / max_side
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            return cv2.resize(host_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        return host_rgb
    return cv2.resize(host_rgb, (512, 512), interpolation=cv2.INTER_LANCZOS4)

def decode_image_bytes(raw_bytes: bytes, label: str = "gambar") -> np.ndarray:
    if not raw_bytes:
        raise ValueError(f"File {label} kosong.")
    nparr = np.frombuffer(raw_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"File {label} tidak bisa dibaca sebagai gambar (PNG/JPG/BMP/WebP).")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def build_watermark_from_bytes(raw_bytes: bytes, size: int) -> np.ndarray:
    nparr = np.frombuffer(raw_bytes, np.uint8)
    wm = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if wm is None:
        raise ValueError("Gagal membaca gambar logo watermark.")
    wm = cv2.resize(wm, (size, size), interpolation=cv2.INTER_AREA)
    _, wm_bin = cv2.threshold(wm, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return wm_bin.astype(np.uint8)

def build_watermark_from_text(text: str, size: int) -> np.ndarray:
    """Render teks menjadi bitmap biner yang rapi dan terpusat di tengah kanvas."""
    pil_img = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(pil_img)
    text = text.strip() or "HAK CIPTA"
    max_dim = max(16, size - 8)

    font = ImageFont.load_default()
    for fs in range(max(10, size // 2), 7, -1):
        try:
            cand = ImageFont.truetype("arial.ttf", fs)
        except Exception:
            cand = ImageFont.load_default()
            font = cand
            break
        bbox = draw.textbbox((0, 0), text, font=cand)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw <= max_dim and th <= max_dim:
            font = cand
            break
        font = cand

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) // 2 - bbox[0]
    y = (size - th) // 2 - bbox[1]
    draw.text((x, y), text, fill=255, font=font)
    return (np.array(pil_img) > 127).astype(np.uint8)

def apply_morphology(wm: np.ndarray, op: str = 'close', ksize: int = 3) -> np.ndarray:
    """
    Operasi morfologi pada citra biner (0/1).
    - raw        : tanpa perubahan
    - close      : menutup lubang kecil & menyambung celah pada logo
    - open       : menghapus bintik noise kecil di luar objek logo
    - dilate     : menebalkan goresan logo agar lebih kuat menahan gangguan
    - erode      : menipiskan goresan logo
    - gradient   : mengambil tepi/kontur logo
    - open_close : pembersihan kombinasi pasca-ekstraksi (opening lalu closing)
    """
    if op == 'raw' or not op:
        return wm.copy()
    ksize = max(2, min(7, int(ksize)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    wm8 = (wm * 255).astype(np.uint8)
    if op == 'open_close':
        opened = cv2.morphologyEx(wm8, cv2.MORPH_OPEN, kernel)
        result = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    else:
        ops = {
            'erode'    : lambda: cv2.erode(wm8, kernel),
            'dilate'   : lambda: cv2.dilate(wm8, kernel),
            'open'     : lambda: cv2.morphologyEx(wm8, cv2.MORPH_OPEN, kernel),
            'close'    : lambda: cv2.morphologyEx(wm8, cv2.MORPH_CLOSE, kernel),
            'gradient' : lambda: cv2.morphologyEx(wm8, cv2.MORPH_GRADIENT, kernel),
        }
        result = ops.get(op, ops['close'])()
    return (result > 127).astype(np.uint8)

def get_embed_positions(total_pixels: int, n_pos: int, key: int) -> np.ndarray:
    """Pilih n_pos posisi piksel acak tanpa pengulangan berdasarkan secret key."""
    rng = np.random.default_rng(key)
    return rng.choice(total_pixels, size=n_pos, replace=False)

def _channel_plan(n_bits: int) -> list:
    """Bagi bit watermark ke 3 kanal (R, G, B) secara merata dan tanpa tumpang tindih."""
    edges = np.linspace(0, n_bits, 4).astype(int)
    return [(int(edges[c]), int(edges[c + 1])) for c in range(3)]

def embed_lsb(host: np.ndarray, watermark: np.ndarray, key: int = 20260511, n_lsb: int = 1) -> tuple:
    """
    Sisipkan bit watermark ke n_lsb bit terendah (LSB) kanal R, G, B secara acak berdasarkan key.
    """
    stego = host.copy()
    H, W, _ = host.shape
    wm_flat = watermark.ravel().astype(np.uint8)
    n_bits  = wm_flat.size
    n_lsb   = max(1, min(4, int(n_lsb)))
    if n_bits > H * W * 3 * n_lsb:
        raise ValueError(
            f"Ukuran watermark ({watermark.shape[1]}×{watermark.shape[0]} = {n_bits:,} bit) "
            f"melebihi kapasitas citra host ({H*W*3*n_lsb:,} bit pada {n_lsb} LSB)."
        )

    mask    = np.uint8((0xFF << n_lsb) & 0xFF)
    weights = (1 << np.arange(n_lsb)).astype(np.uint8)

    for ch, (start, end) in enumerate(_channel_plan(n_bits)):
        bits = wm_flat[start:end]
        if bits.size == 0:
            continue
        pad    = (-bits.size) % n_lsb
        groups = np.concatenate([bits, np.zeros(pad, np.uint8)]).reshape(-1, n_lsb)
        packed = (groups * weights).sum(axis=1).astype(np.uint8)

        ch_flat   = stego[:, :, ch].ravel()
        positions = get_embed_positions(ch_flat.size, packed.size, key + ch)
        ch_flat[positions] = (ch_flat[positions] & mask) | packed
        stego[:, :, ch] = ch_flat.reshape(H, W)

    # Secret key sengaja tidak disimpan ke metadata demi keamanan hak cipta.
    meta = {
        "host_shape" : list(host.shape),
        "wm_shape"   : list(watermark.shape),
        "n_lsb"      : int(n_lsb),
        "host_hash"  : compute_sha256(host),
        "stego_hash" : compute_sha256(stego),
        "wm_hash"    : compute_sha256(watermark),
        "timestamp"  : datetime.now().isoformat(),
    }
    return stego, meta

def extract_lsb(stego: np.ndarray, key: int, n_lsb: int, wm_shape: tuple) -> np.ndarray:
    """Ekstrak watermark biner dari citra stego tanpa memerlukan citra host asli (blind watermarking)."""
    H, W, _ = stego.shape
    wm_h, wm_w = int(wm_shape[0]), int(wm_shape[1])
    if wm_h < 1 or wm_w < 1:
        raise ValueError("Ukuran watermark harus minimal 1×1 piksel.")
    n_bits  = wm_h * wm_w
    n_lsb   = max(1, min(4, int(n_lsb)))
    max_cap = H * W * 3 * n_lsb
    if n_bits > max_cap:
        raise ValueError(
            f"Ukuran watermark ({wm_w}×{wm_h} = {n_bits:,} bit) melebihi kapasitas gambar ini "
            f"({max_cap:,} bit pada {n_lsb} LSB)."
        )

    wm_flat = np.zeros(n_bits, dtype=np.uint8)
    for ch, (start, end) in enumerate(_channel_plan(n_bits)):
        n = end - start
        if n <= 0:
            continue
        n_pos     = -(-n // n_lsb)
        ch_flat   = stego[:, :, ch].ravel()
        positions = get_embed_positions(ch_flat.size, n_pos, key + ch)
        vals      = ch_flat[positions].astype(np.uint8)
        bits      = ((vals[:, None] >> np.arange(n_lsb)) & 1).astype(np.uint8).ravel()
        wm_flat[start:end] = bits[:n]

    return wm_flat.reshape(wm_h, wm_w)

def build_tamper_map(stego_rgb: np.ndarray, wm_orig: np.ndarray, wm_ext: np.ndarray,
                     key: int, n_lsb: int) -> tuple:
    """
    Petakan bit watermark yang rusak kembali ke koordinat piksel (y, x) di citra yang diperiksa.
    Berguna untuk membuktikan secara visual bagian mana dari citra yang telah dimanipulasi.
    """
    H, W, _ = stego_rgb.shape
    n_bits  = wm_orig.size
    n_lsb   = max(1, min(4, int(n_lsb)))
    err_mask_flat = (wm_orig.ravel() != wm_ext.ravel())
    tamper_mask = np.zeros((H, W), dtype=np.uint8)  

    for ch, (start, end) in enumerate(_channel_plan(n_bits)):
        n = end - start
        if n <= 0:
            continue
        n_pos     = -(-n // n_lsb)
        positions = get_embed_positions(H * W, n_pos, key + ch)
        err_slice = err_mask_flat[start:end]
        pad = (-err_slice.size) % n_lsb
        if pad:
            err_slice = np.concatenate([err_slice, np.zeros(pad, dtype=bool)])
        pixel_err = err_slice.reshape(-1, n_lsb).any(axis=1)
        bad_pos   = positions[pixel_err]
        if bad_pos.size:
            ys, xs = np.unravel_index(bad_pos, (H, W))
            tamper_mask[ys, xs] = 255

    # Tebalkan titik error sedikit dengan dilasi agar mudah terlihat mata manusia
    vis_mask = cv2.dilate(tamper_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    gray = cv2.cvtColor(stego_rgb, cv2.COLOR_RGB2GRAY)
    base = np.stack([gray, gray, gray], axis=2).astype(np.float32) * 0.55
    red  = np.zeros_like(base)
    red[:, :, 0] = 235.0
    red[:, :, 1] = 38.0
    red[:, :, 2] = 38.0
    alpha = (vis_mask[:, :, None] > 0).astype(np.float32) * 0.85
    overlay = np.clip(base * (1.0 - alpha) + red * alpha, 0, 255).astype(np.uint8)

    n_bad_px = int(np.sum(tamper_mask > 0))
    return overlay, n_bad_px

def clean_extracted(wm: np.ndarray, op: str = 'open_close', ksize: int = 3) -> np.ndarray:
    """Pembersihan morfologi pasca-ekstraksi."""
    return apply_morphology(wm, op=op, ksize=ksize)

# Watermark acuan (untuk BER/NC & peta tamper) disimpan di memori dan disk.
_REF = {"wm": None}
REF_WM_PATH = OUTPUT_DIR / "watermark_reference.npy"

def set_reference_wm(wm: np.ndarray) -> None:
    _REF["wm"] = wm
    try:
        np.save(REF_WM_PATH, wm)
    except Exception:
        pass

def get_reference_wm():
    if _REF["wm"] is None and REF_WM_PATH.exists():
        try:
            _REF["wm"] = np.load(REF_WM_PATH)
        except Exception:
            return None
    return _REF["wm"]

def verify_watermark(wm_original: np.ndarray, wm_extracted: np.ndarray) -> dict:
    o = wm_original.astype(np.float64)
    e = wm_extracted.astype(np.float64)
    n_total = int(o.size)
    n_error = int(np.sum(wm_original != wm_extracted))
    ber     = float(n_error / n_total)
    denom   = float(np.sqrt(np.sum(o ** 2)) * np.sqrt(np.sum(e ** 2))) + 1e-10
    nc      = float(np.sum(o * e) / denom)
    return {"BER": round(ber, 6), "NC": round(nc, 4), "n_error": n_error, "n_total": n_total}

def compute_quality(original: np.ndarray, stego: np.ndarray) -> dict:
    mse_val  = float(np.mean((original.astype(float) - stego.astype(float)) ** 2))
    psnr_val = float(psnr(original, stego, data_range=255))
    ssim_val = float(ssim(original, stego, data_range=255, channel_axis=2))
    return {"PSNR(dB)": round(psnr_val, 2), "SSIM": round(ssim_val, 4), "MSE": round(mse_val, 4)}

def img_to_base64_png(img: np.ndarray, is_gray: bool = False) -> str:
    if is_gray:
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        _, buf = cv2.imencode('.png', img)
    else:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode('.png', bgr)
    return f"data:image/png;base64,{base64.b64encode(buf).decode('ascii')}"

# ─── Simulasi Serangan & Manipulasi ──────────────────────────────────

ATTACK_SUITE = [
    ("none",       0,    "Tanpa serangan (kontrol)"),
    ("jpeg",       95,   "Kompresi JPEG Q95"),
    ("jpeg",       75,   "Kompresi JPEG Q75"),
    ("noise",      2,    "Noise Gaussian σ=2"),
    ("noise",      10,   "Noise Gaussian σ=10"),
    ("saltpepper", 0.01, "Salt & pepper 1%"),
    ("saltpepper", 0.05, "Salt & pepper 5%"),
    ("saltpepper", 0.10, "Salt & pepper 10%"),
    ("blur",       3,    "Gaussian blur 3×3"),
    ("resize",     0.5,  "Resize 50% lalu kembali"),
    ("crop",       0.5,  "Crop: blok kiri-atas 25% area dihitamkan"),
    ("rotate",     1,    "Rotasi 1°"),
]

def apply_attack(img_rgb: np.ndarray, name: str, p: float) -> np.ndarray:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    rng = np.random.default_rng(0)
    if name == "jpeg":
        _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, int(p)])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif name == "noise":
        out = np.clip(bgr.astype(float) + rng.normal(0, p, bgr.shape), 0, 255).astype(np.uint8)
    elif name == "saltpepper":
        out = bgr.copy()
        m = rng.random((h, w))
        out[m < p / 2] = 0
        out[m > 1 - p / 2] = 255
    elif name == "blur":
        k = int(p) | 1
        out = cv2.GaussianBlur(bgr, (k, k), 0)
    elif name == "resize":
        nw, nh = max(1, int(w * p)), max(1, int(h * p))
        small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif name == "crop":
        out = bgr.copy()
        sd = max(1, int(min(h, w) * p))
        out[:sd, :sd] = 0
    elif name == "area_edit":
        # Simulasi penimpaan/penyuntingan area tengah-kanan gambar
        out = bgr.copy()
        y1, y2 = int(h * 0.28), int(h * 0.62)
        x1, x2 = int(w * 0.35), int(w * 0.72)
        cv2.rectangle(out, (x1, y1), (x2, y2), (25, 25, 25), -1)
        cv2.putText(out, "EDITED", (x1 + 10, (y1 + y2) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 512.0), (240, 240, 240), 2)
    elif name == "pixel_1":
        out = bgr.copy()
        out[0, 0, 2] = np.uint8((int(out[0, 0, 2]) + 1) % 256)
    elif name == "rotate":
        M = cv2.getRotationMatrix2D((w / 2, h / 2), p, 1.0)
        out = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR)
    else:
        out = bgr
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

# ═════════════════════════════════════════════════════════════════════
#  HTML & JS FRONTEND
# ═════════════════════════════════════════════════════════════════════

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Watermarking Citra Digital — Steganografi LSB &amp; Operasi Morfologi</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&family=Instrument+Sans:wght@400;500;600&family=JetBrains+Mono&display=swap" rel="stylesheet">
<style>
:root{--paper:#EDF0EA;--panel:#F8F9F5;--ink:#15201A;--mute:#5E6B63;--line:#CBD3C8;--accent:#2433D1;--accent-d:#1A27A8;--signal:#E5A100;--ok:#1E7B4F;--bad:#B3321F;--warn:#9A5B00;--r:6px}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font:15px/1.55 'Instrument Sans',system-ui,sans-serif;background:var(--paper);color:var(--ink);display:grid;grid-template-columns:256px 1fr;min-height:100vh}
h1,h2,h3{font-family:'Bricolage Grotesque',sans-serif;letter-spacing:-.01em}
:focus-visible{outline:3px solid var(--signal);outline-offset:2px}
.side{background:var(--ink);color:#DCE3DB;padding:26px 18px;position:sticky;top:0;height:100vh;display:flex;flex-direction:column;gap:24px}
.brand h1{font-size:20px;color:#fff;line-height:1.18}
.brand p{font-size:12.5px;color:#93A39A;margin-top:6px}
.nav{display:flex;flex-direction:column;gap:4px}
.nav button{all:unset;cursor:pointer;padding:10px 12px;border-radius:var(--r);font-weight:500;display:flex;flex-direction:column;border-left:3px solid transparent}
.nav button small{font-size:12px;color:#8FA197;font-weight:400}
.nav button:hover{background:#1F2D26}
.nav button[aria-selected=true]{background:#24352C;border-left-color:var(--signal);color:#fff}
.nav button:focus-visible{outline:3px solid var(--signal)}
.chips{margin-top:auto;display:flex;flex-direction:column;gap:6px;font-size:12px;color:#93A39A}
.chip{display:flex;align-items:center;gap:8px}
.chip i{width:8px;height:8px;border-radius:50%;background:#58665E}
.chip.on i{background:#4ADE80}
.chip.off i{background:#F87171}
main{padding:32px 40px 60px;max-width:1280px;width:100%}
.page{display:none}.page.on{display:block}
.page>header{margin-bottom:22px;max-width:68ch}
.page>header h2{font-size:29px;line-height:1.12}
.page>header p{color:var(--mute);margin-top:8px}
.work{display:grid;grid-template-columns:minmax(320px,410px) 1fr;gap:30px;align-items:start}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:20px}
.panel h3{font-size:15.5px;margin-bottom:12px}
.field{margin-bottom:15px}
.field>label,.lbl{display:block;font-size:13px;font-weight:600;margin-bottom:6px}
.hint{font-size:12.5px;color:var(--mute);margin-top:5px}
input[type=text],input[type=number],select{width:100%;font:inherit;font-size:14px;padding:9px 11px;background:#fff;border:1px solid var(--line);border-radius:var(--r);color:var(--ink)}
input:focus,select:focus{border-color:var(--accent);outline:none;box-shadow:0 0 0 3px rgba(36,51,209,.18)}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.drop{position:relative;border:1.5px dashed #9FAC9E;border-radius:var(--r);padding:15px;text-align:center;background:#fff;cursor:pointer;min-height:88px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px}
.drop:hover,.drop.over{border-color:var(--accent);background:#F1F3FF}
.drop input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.drop span{font-size:13px;color:var(--mute)}
.drop img{max-height:110px;max-width:100%;border-radius:4px;display:none}
.drop.has span{display:none}
.seg{display:flex;border:1px solid var(--line);border-radius:var(--r);overflow:hidden;margin-bottom:10px;background:#fff}
.seg button{all:unset;flex:1;text-align:center;padding:7px 6px;font-size:13px;font-weight:500;cursor:pointer;color:var(--mute)}
.seg button[aria-pressed=true]{background:var(--ink);color:#fff}
.seg button:focus-visible{outline:3px solid var(--signal);outline-offset:-3px}
.btn{font:inherit;font-weight:600;font-size:14.5px;background:var(--accent);color:#fff;border:0;border-radius:var(--r);padding:12px 18px;cursor:pointer;width:100%;display:inline-flex;gap:8px;justify-content:center;align-items:center;text-decoration:none}
.btn:hover{background:var(--accent-d)}
.btn:disabled{opacity:.55;cursor:wait}
.btn.ghost{background:transparent;color:var(--accent);border:1px solid var(--line);width:auto;padding:7px 11px;font-size:13px}
.btn.ghost:hover{background:#fff}
.btn.sm{padding:6px 10px;font-size:12.5px}
.spin{width:15px;height:15px;border:2px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:sp .7s linear infinite;display:none}
.busy .spin{display:inline-block}
@keyframes sp{to{transform:rotate(360deg)}}
.empty{border:1.5px dashed var(--line);border-radius:var(--r);padding:52px 26px;color:var(--mute);text-align:center}
.empty b{display:block;font-family:'Bricolage Grotesque';font-size:18px;color:var(--ink);margin-bottom:6px}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin:0 0 18px}
.metrics div{padding:12px 14px;border-right:1px solid var(--line)}
.metrics div:last-child{border-right:0}
.metrics strong{display:block;font:600 23px 'Bricolage Grotesque';line-height:1.15}
.metrics span{font-size:12px;color:var(--mute)}
.metrics em{font-style:normal;font-size:11.5px;font-weight:600;color:var(--ok)}
.viewer{border:1px solid var(--line);border-radius:var(--r);overflow:hidden;background:#fff}
.vbar{display:flex;gap:6px;padding:10px;border-bottom:1px solid var(--line);align-items:center;flex-wrap:wrap}
.vbar .seg{margin:0}
.vbar .vcap{margin-left:auto;font-size:12.5px;color:var(--mute)}
.stage{position:relative;aspect-ratio:1;max-height:540px;margin:0 auto;background:#fff;user-select:none}
.stage img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:none}
.stage img.show{display:block}
#v-host{clip-path:inset(0 calc(100% - var(--pos,50%)) 0 0)}
.divider{position:absolute;top:0;bottom:0;left:var(--pos,50%);width:2px;background:var(--signal);display:none;pointer-events:none}
.divider:after{content:'';position:absolute;top:50%;left:-9px;width:20px;height:20px;border-radius:50%;background:var(--signal);border:3px solid #fff;transform:translateY(-50%)}
.stage.cmp .divider{display:block}
.morph-cmp{display:none;padding:24px;grid-template-columns:1fr 1fr;gap:20px;align-items:center;justify-items:center;min-height:320px}
.morph-cmp.show{display:grid}
.morph-box{text-align:center}
.morph-box img{width:190px;height:190px;image-rendering:pixelated;border:1px solid var(--line);background:#fff;border-radius:4px;display:block;margin:0 auto 8px}
.morph-box b{font-size:13px;display:block}
.morph-box small{font-size:12px;color:var(--mute)}
.slider{width:100%;display:none;accent-color:var(--signal);margin:0}
.slider.show{display:block}
.hashbox{margin-top:14px;display:flex;gap:10px;align-items:center;font-size:12.5px}
.mono{font-family:'JetBrains Mono',monospace;font-size:11.5px;word-break:break-all;background:#fff;border:1px solid var(--line);border-radius:var(--r);padding:8px 10px;flex:1}
.dl{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.badge{display:inline-block;font-size:12.5px;font-weight:600;padding:3px 10px;border-radius:99px;background:#E1EFE6;color:var(--ok)}
.badge.bad{background:#F6E1DC;color:var(--bad)}
.badge.warn{background:#FDF0D5;color:var(--warn)}
.tbl{width:100%;border-collapse:collapse;font-size:13.5px}
.tbl th{text-align:left;font-weight:600;color:var(--mute);font-size:12.5px;padding:8px 10px;border-bottom:1px solid var(--line)}
.tbl td{padding:8px 10px;border-bottom:1px solid #E3E8E0;vertical-align:middle}
.tbl img{width:48px;height:48px;image-rendering:pixelated;border:1px solid var(--line);background:#fff;display:block}
.tbl tr.ctl td{background:#F1F3EE}
.sum{font:600 20px 'Bricolage Grotesque';margin-bottom:12px}
.exres{display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap}
.wm-pair{display:flex;gap:14px;flex-wrap:wrap}
.wm-card{text-align:center}
.wm-card img{width:150px;height:150px;image-rendering:pixelated;border:1px solid var(--line);background:#fff;border-radius:4px;display:block}
.wm-card small{display:block;margin-top:5px;font-size:12px;color:var(--mute)}
.flist{max-height:300px;overflow:auto;border:1px solid var(--line);border-radius:var(--r);background:#fff}
.flist button{all:unset;display:block;box-sizing:border-box;width:100%;padding:8px 12px;cursor:pointer;font-size:13.5px;border-bottom:1px solid #EEF1EC}
.flist button:hover{background:#F1F3FF}
.flist button[aria-pressed=true]{background:var(--ink);color:#fff}
.flist p{padding:14px;color:var(--mute);font-size:13px}
.prev{min-height:260px;border:1px solid var(--line);border-radius:var(--r);background:#fff;display:flex;align-items:center;justify-content:center;padding:10px;color:var(--mute);font-size:13px}
.prev img{max-width:100%;max-height:300px;display:none}
.card-gap{margin-bottom:16px}
.sim-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px}
.guide-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:18px}
.guide-card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:20px}
.guide-card h3{font-size:16.5px;margin-bottom:8px}
.guide-card p,.guide-card li{font-size:14px;color:#2C3831;line-height:1.6}
.guide-card ul,.guide-card ol{padding-left:20px;margin-top:6px;display:flex;flex-direction:column;gap:6px}
.step-flow{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:12px}
.step-box{background:#fff;border:1px solid var(--line);border-radius:var(--r);padding:14px}
.step-box b{display:block;font-size:13.5px;margin-bottom:4px;color:var(--accent)}
.step-box span{font-size:13px;color:var(--mute)}
.callout{background:#F1F3FF;border-left:4px solid var(--accent);padding:12px 14px;border-radius:4px;font-size:13.5px;margin-top:10px}
#toasts{position:fixed;right:18px;bottom:18px;display:flex;flex-direction:column;gap:8px;z-index:9}
.toast{background:var(--ink);color:#fff;padding:11px 16px;border-radius:var(--r);font-size:13.5px;max-width:360px;border-left:4px solid var(--signal)}
.toast.err{border-left-color:#F87171}.toast.ok{border-left-color:#4ADE80}
@media(max-width:960px){body{grid-template-columns:1fr}.side{position:static;height:auto;padding:16px}.nav{flex-direction:row;flex-wrap:wrap}.nav button small{display:none}.chips{display:none}main{padding:22px 16px 48px}.work,.guide-grid,.step-flow{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}.metrics div:nth-child(2){border-right:0}.metrics div:nth-child(-n+2){border-bottom:1px solid var(--line)}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;scroll-behavior:auto!important}}
</style>
</head>
<body>
<aside class="side">
  <div class="brand">
    <h1>Watermarking Citra Digital</h1>
    <p>Steganografi LSB &amp; Operasi Morfologi untuk Perlindungan Hak Cipta Digital</p>
  </div>
  <nav class="nav" role="tablist" aria-label="Menu utama">
    <button role="tab" data-tab="embed" aria-selected="true">Sisipkan<small>Tanam tanda air tak terlihat</small></button>
    <button role="tab" data-tab="extract" aria-selected="false">Ekstrak &amp; Cek Keaslian<small>Buktikan hak cipta &amp; manipulasi</small></button>
    <button role="tab" data-tab="attack" aria-selected="false">Uji Ketahanan<small>Simulasi serangan pada citra</small></button>
    <button role="tab" data-tab="gallery" aria-selected="false">Galeri Citra<small>Pilih dari folder proyek</small></button>
    <button role="tab" data-tab="guide" aria-selected="false">Panduan Awam<small>Fungsi, teknik, kelebihan &amp; batas</small></button>
  </nav>
  <div class="chips" id="chips" aria-label="Status sistem"></div>
</aside>

<main>
<!-- TAB 1: SISIPKAN -->
<section class="page on" id="p-embed">
  <header>
    <h2>Sisipkan tanda air tak terlihat (Invisible Watermark)</h2>
    <p>Tanda air (logo atau teks hak cipta) dirapikan memakai <b>operasi morfologi</b>, lalu disebar acak ke bit terendah (<b>LSB</b>) piksel gambar memakai <b>Secret Key</b> sehingga tidak terlihat oleh mata manusia.</p>
    <div class="callout"><b>Fungsi Utama:</b> Melindungi hak cipta foto/karya digital tanpa merusak tampilan (tanpa tulisan tempelan terlihat), membuktikan kepemilikan dengan <i>Secret Key</i>, serta mendeteksi jika gambar pernah diubah/dimanipulasi.</div>
  </header>
  <div class="work">
    <div class="panel">
      <div class="field">
        <span class="lbl">1. Citra Host (Gambar yang ingin dilindungi)</span>
        <div class="drop" id="host-drop"><input type="file" id="host-file" accept="image/*" aria-label="Unggah citra host"><span>Seret gambar ke sini atau klik untuk memilih</span><img id="host-thumb" alt="Pratinjau host"></div>
        <div class="hint"><button class="btn ghost sm" type="button" id="btn-default-host">Pakai host bawaan</button></div>
      </div>
      <div class="field">
        <label for="host-size">Ukuran proses citra host</label>
        <select id="host-size">
          <option value="512" selected>512 × 512 piksel (Standar uji cepat)</option>
          <option value="original">Pertahankan rasio asli (maks 1280 px — untuk foto karya)</option>
        </select>
      </div>
      <div class="field">
        <span class="lbl">2. Tanda Air / Watermark Hak Cipta</span>
        <div class="seg" id="wm-src"><button type="button" aria-pressed="true" data-v="logo">Gambar</button><button type="button" aria-pressed="false" data-v="text">Teks</button><button type="button" aria-pressed="false" data-v="default">Logo bawaan</button></div>
        <div id="wm-logo"><div class="drop" id="wm-drop"><input type="file" id="wm-file" accept="image/*" aria-label="Unggah logo watermark"><span>Unggah logo (PNG/JPG)</span><img id="wm-thumb" alt="Pratinjau watermark"></div></div>
        <div id="wm-txt" hidden><input type="text" id="wm-text" placeholder="Contoh: © Karya Budi 2026" maxlength="24" aria-label="Teks watermark"></div>
        <div class="hint">Logo/teks otomatis diubah ke hitam-putih biner (Otsu) 96×96 bit.</div>
      </div>
      <div class="row2">
        <div class="field">
          <label for="wm-morph">3. Operasi Morfologi</label>
          <select id="wm-morph">
            <option value="close" selected>Closing (tutup lubang &amp; rapikan)</option>
            <option value="open">Opening (buang bintik noise)</option>
            <option value="dilate">Dilasi (tebalkan garis logo)</option>
            <option value="erode">Erosi (tipiskan garis logo)</option>
            <option value="gradient">Gradient (ambil tepi logo)</option>
            <option value="raw">Tanpa morfologi</option>
          </select>
        </div>
        <div class="field"><label for="wm-ksize">Ukuran Kernel</label><select id="wm-ksize"><option value="2">2 × 2</option><option value="3" selected>3 × 3</option><option value="5">5 × 5</option></select></div>
      </div>
      <div class="hint" style="margin:-10px 0 14px">Morfologi merapikan/menguatkan struktur logo biner sebelum disisipkan ke piksel gambar.</div>
      <div class="row2">
        <div class="field"><label for="embed-key">4. Secret Key (Kunci Rahasia)</label><input type="text" id="embed-key" value="20260511" placeholder="Angka atau kata sandi"></div>
        <div class="field"><label for="embed-nlsb">Jumlah bit LSB</label><select id="embed-nlsb"><option value="1" selected>1 bit (paling halus)</option><option value="2">2 bit</option><option value="3">3 bit</option><option value="4">4 bit (kapasitas besar)</option></select></div>
      </div>
      <button class="btn" id="btn-embed"><span class="spin"></span><span class="t">Sisipkan Watermark</span></button>
    </div>

    <div>
      <div class="empty" id="embed-empty"><b>Belum ada hasil penyisipan</b>Pilih gambar host dan watermark di sebelah kiri, lalu klik <i>Sisipkan Watermark</i>. Hasil perbandingan visual, efek morfologi, dan sidik jari SHA-256 akan muncul di sini.</div>
      <div id="embed-result" hidden>
        <div class="metrics">
          <div><strong id="m-psnr">–</strong><span>PSNR (dB)</span><br><em id="m-psnr-v"></em></div>
          <div><strong id="m-ssim">–</strong><span>SSIM (Kemiripan)</span><br><em id="m-ssim-v"></em></div>
          <div><strong id="m-mse">–</strong><span>MSE (Galat Piksel)</span></div>
          <div><strong id="m-bits">–</strong><span>Bit Disisipkan</span><br><em id="m-cap-v" style="color:var(--mute);font-weight:500"></em></div>
        </div>
        <div class="viewer">
          <div class="vbar">
            <div class="seg" id="vmode">
              <button type="button" aria-pressed="true" data-v="cmp">Bandingkan Asli vs Hasil</button>
              <button type="button" aria-pressed="false" data-v="diff">Peta Perubahan (20×)</button>
              <button type="button" aria-pressed="false" data-v="wm">Efek Morfologi</button>
            </div>
            <span class="vcap" id="vcap">Geser untuk membandingkan asli (kiri) dan ber-watermark (kanan)</span>
          </div>
          <div class="stage cmp" id="stage">
            <img id="v-stego" alt="Gambar ber-watermark">
            <img id="v-host" alt="Gambar asli">
            <img id="v-diff" alt="Peta perubahan">
            <div class="divider"></div>
          </div>
          <div class="morph-cmp" id="morph-cmp">
            <div class="morph-box"><img id="v-wm-raw" alt="Watermark awal"><b>1. Sebelum Morfologi (Otsu)</b><small id="wm-raw-stat"></small></div>
            <div class="morph-box"><img id="v-wm-morph" alt="Watermark setelah morfologi"><b>2. Setelah Morfologi (<span id="wm-morph-lbl"></span>)</b><small id="wm-morph-stat"></small></div>
          </div>
          <input type="range" class="slider show" id="slider" min="0" max="100" value="50" aria-label="Posisi pembanding host dan hasil">
        </div>
        <div class="hashbox"><span>Sidik jari SHA-256 Hasil</span><code class="mono" id="m-hash"></code><button class="btn ghost sm" type="button" id="btn-copy">Salin</button></div>
        <p class="hint">Simpan hasil dalam format <b>PNG</b> atau <b>BMP</b> (lossless) serta simpan file <b>Metadata JSON</b> (tidak berisi Secret Key, aman disimpan sebagai bukti hash SHA-256).</p>
        <div class="dl">
          <a class="btn ghost" id="dl-png" href="#" download="gambar_watermarked.png">Unduh Hasil PNG</a>
          <a class="btn ghost" id="dl-bmp" href="#" download="gambar_watermarked.bmp">Unduh Hasil BMP</a>
          <a class="btn ghost" id="dl-meta" href="#" download="gambar_metadata_hakcipta.json">Unduh Metadata JSON</a>
          <button class="btn ghost" type="button" id="btn-to-extract">Lanjut ke Cek Keaslian &rarr;</button>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- TAB 2: EKSTRAK & CEK KEASLIAN -->
<section class="page" id="p-extract">
  <header>
    <h2>Ekstrak tanda air &amp; buktikan manipulasi</h2>
    <p>Buktikan <b>siapa pemilik gambar</b> dengan mengekstrak tanda air memakai Secret Key, sekaligus buktikan <b>apakah gambar pernah diedit/dimanipulasi</b> melalui verifikasi SHA-256, kerusakan bit watermark, dan peta lokasi manipulasi.</p>
  </header>
  <div class="work">
    <div class="panel">
      <div class="field">
        <span class="lbl">1. Citra yang ingin diperiksa</span>
        <div class="drop" id="ext-drop"><input type="file" id="ext-file" accept="image/*" aria-label="Unggah citra stego"><span>Seret citra PNG/JPG/BMP ke sini atau klik</span><img id="ext-thumb" alt="Pratinjau citra uji"></div>
        <div class="hint"><button class="btn ghost sm" type="button" id="btn-cur-stego">Pakai hasil dari tab Sisipkan</button></div>
      </div>

      <div class="field" style="border-top:1px solid var(--line);padding-top:12px">
        <span class="lbl">2. Referensi Bukti Asli (Opsional — untuk cek integritas)</span>
        <div style="display:flex;gap:6px;margin-bottom:6px;flex-wrap:wrap">
          <label class="btn ghost sm" style="cursor:pointer;margin:0">
            Muat Metadata JSON
            <input type="file" id="meta-file" accept=".json,application/json" hidden>
          </label>
          <button class="btn ghost sm" type="button" id="btn-paste-hash">Ambil dari Sesi Ini</button>
        </div>
        <input type="text" id="ext-expected-hash" placeholder="SHA-256 citra stego asli (otomatis terisi dari JSON)" style="font-family:'JetBrains Mono',monospace;font-size:11px;margin-bottom:6px">
        <input type="text" id="ext-expected-wm-hash" placeholder="SHA-256 watermark asli (opsional, dari JSON)" style="font-family:'JetBrains Mono',monospace;font-size:11px">
      </div>

      <div class="row2">
        <div class="field"><label for="ext-key">3. Secret Key</label><input type="text" id="ext-key" value="20260511"></div>
        <div class="field"><label for="ext-nlsb">Jumlah bit LSB</label><select id="ext-nlsb"><option value="1">1 bit</option><option value="2">2 bit</option><option value="3">3 bit</option><option value="4">4 bit</option></select></div>
        <div class="field"><label for="ext-wm-w">Lebar watermark</label><input type="number" id="ext-wm-w" value="96" min="1"></div>
        <div class="field"><label for="ext-wm-h">Tinggi watermark</label><input type="number" id="ext-wm-h" value="96" min="1"></div>
      </div>

      <div class="row2">
        <div class="field">
          <label for="ext-morph">Pembersihan Morfologi</label>
          <select id="ext-morph">
            <option value="open_close" selected>Opening + Closing (Standar)</option>
            <option value="close">Closing saja (tutup lubang)</option>
            <option value="open">Opening saja (buang noise)</option>
            <option value="dilate">Dilasi (tebalkan)</option>
            <option value="raw">Tanpa pembersihan</option>
          </select>
        </div>
        <div class="field"><label for="ext-ksize">Kernel Pembersihan</label><select id="ext-ksize"><option value="2">2 × 2</option><option value="3" selected>3 × 3</option><option value="5">5 × 5</option></select></div>
      </div>

      <button class="btn" id="btn-extract"><span class="spin"></span><span class="t">Periksa Keaslian &amp; Ekstrak Watermark</span></button>

      <div class="field" style="margin-top:14px;border-top:1px solid var(--line);padding-top:12px;margin-bottom:0">
        <span class="lbl">Simulasi Pembuktian Manipulasi (Untuk Demo Awam)</span>
        <div class="hint" style="margin-top:0;margin-bottom:6px">Uji bagaimana sistem mendeteksi jika gambar diubah pihak lain:</div>
        <div class="sim-grid">
          <button class="btn ghost sm" type="button" id="btn-sim-1px">Ubah 1 Piksel</button>
          <button class="btn ghost sm" type="button" id="btn-sim-edit">Edit / Coret Area</button>
          <button class="btn ghost sm" type="button" id="btn-sim-jpeg">Kompres JPEG Q80</button>
          <button class="btn ghost sm" type="button" id="btn-sim-reset">Reset Hasil Asli</button>
        </div>
      </div>
    </div>

    <div>
      <div class="empty" id="ext-empty"><b>Belum ada hasil pemeriksaan</b>Unggah citra stego atau ambil hasil dari tab Sisipkan, lalu klik <i>Periksa Keaslian &amp; Ekstrak Watermark</i>.</div>
      <div id="ext-result" hidden>
        <div class="panel card-gap" id="verdict-card">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:10px">
            <h3 style="margin:0">Kesimpulan Pemeriksaan</h3>
            <span class="badge" id="hc-badge">Status</span>
          </div>
          <p id="hc-summary" style="font-size:14px;margin-bottom:10px"></p>
          <div style="display:grid;gap:8px;font-size:12px">
            <div><span style="color:var(--mute)">SHA-256 Citra Diperiksa:</span><code class="mono" id="hc-found" style="display:block;margin-top:3px">–</code></div>
            <div id="hc-exp-wrap"><span style="color:var(--mute)">SHA-256 Referensi Asli:</span><code class="mono" id="hc-exp" style="display:block;margin-top:3px">–</code></div>
            <div id="hc-wm-wrap" hidden><span style="color:var(--mute)">Status Hash Watermark Tersembunyi:</span> <b id="hc-wm-status">–</b></div>
          </div>
        </div>

        <div class="panel card-gap">
          <h3>Watermark Hasil Ekstraksi</h3>
          <div class="exres">
            <div class="wm-pair">
              <div class="wm-card">
                <img id="img-extracted" alt="Watermark hasil ekstraksi mentah">
                <small>Hasil Mentah (LSB)</small>
              </div>
              <div class="wm-card" id="ext-clean-box">
                <img id="img-cleaned" alt="Watermark setelah pembersihan morfologi">
                <small>Setelah Morfologi</small>
              </div>
            </div>
            <div style="flex:1;min-width:220px">
              <div class="metrics" id="ext-metrics" style="grid-template-columns:1fr 1fr;margin-bottom:12px">
                <div><strong id="e-ber">–</strong><span>BER (Rasio Error Bit)</span><br><em id="e-ber-v" style="color:var(--mute);font-weight:500"></em></div>
                <div><strong id="e-nc">–</strong><span>NC (Kemiripan Logo)</span><br><em id="e-nc-v" style="color:var(--mute);font-weight:500"></em></div>
              </div>
              <span class="badge" id="e-badge">Ekstraksi selesai</span>
              <p class="hint" id="e-note"></p>
              <p class="hint" id="e-clean-note"></p>
            </div>
          </div>
        </div>

        <div class="panel" id="tamper-map-card" hidden>
          <h3>Peta Lokasi Manipulasi (Tamper Localization)</h3>
          <p class="hint" style="margin-top:0;margin-bottom:10px" id="tamper-map-note"></p>
          <img id="img-tamper-map" alt="Peta lokasi piksel yang dimanipulasi" style="max-width:100%;max-height:380px;border:1px solid var(--line);border-radius:4px;display:block">
        </div>
      </div>
    </div>
  </div>
</section>

<!-- TAB 3: UJI KETAHANAN -->
<section class="page" id="p-attack">
  <header>
    <h2>Uji ketahanan watermark (Robustness Test)</h2>
    <p>Citra ber-watermark diuji terhadap 12 skenario (kompresi JPEG, noise, blur, ubah ukuran, crop, dan rotasi) untuk melihat batas kekuatan metode LSB serta seberapa jauh operasi morfologi membantu membersihkan hasil ekstraksi.</p>
  </header>
  <div class="work">
    <div class="panel">
      <div class="field">
        <span class="lbl">Citra stego untuk diuji</span>
        <div class="drop" id="atk-drop"><input type="file" id="atk-file" accept="image/*" aria-label="Unggah citra stego untuk diuji"><span>Seret citra stego ke sini atau klik</span><img id="atk-thumb" alt="Pratinjau stego"></div>
        <div class="hint"><button class="btn ghost sm" type="button" id="btn-atk-cur">Pakai hasil dari tab Sisipkan</button></div>
      </div>
      <div class="row2">
        <div class="field"><label for="atk-key">Secret Key</label><input type="text" id="atk-key" value="20260511"></div>
        <div class="field"><label for="atk-nlsb">Jumlah bit LSB</label><select id="atk-nlsb"><option value="1">1 bit</option><option value="2">2 bit</option><option value="3">3 bit</option><option value="4">4 bit</option></select></div>
      </div>
      <div class="row2">
        <div class="field">
          <label for="atk-morph">Morfologi Pembersih</label>
          <select id="atk-morph">
            <option value="open_close" selected>Opening + Closing</option>
            <option value="close">Closing saja</option>
            <option value="open">Opening saja</option>
          </select>
        </div>
        <div class="field"><label for="atk-ksize">Kernel</label><select id="atk-ksize"><option value="2">2 × 2</option><option value="3" selected>3 × 3</option><option value="5">5 × 5</option></select></div>
      </div>
      <p class="hint" style="margin:0 0 14px">Perlu watermark acuan dari proses penyisipan terakhir agar BER &amp; NC dapat dihitung otomatis.</p>
      <button class="btn" id="btn-attack"><span class="spin"></span><span class="t">Jalankan Semua Uji Serangan</span></button>
    </div>
    <div>
      <div class="empty" id="atk-empty"><b>Belum ada hasil uji</b>Jalankan pengujian untuk melihat serangan mana yang masih bisa ditahan oleh watermark LSB dan mana yang menghancurkan bit LSB.</div>
      <div id="atk-result" hidden>
        <div class="sum" id="atk-sum"></div>
        <div style="overflow-x:auto">
          <table class="tbl">
            <thead><tr><th>Skenario Serangan</th><th>PSNR vs Stego (dB)</th><th>BER Mentah</th><th>NC Mentah</th><th>Ekstrak Mentah</th><th>BER + Morfologi</th><th>NC + Morfologi</th><th>+ Morfologi</th><th>Status</th></tr></thead>
            <tbody id="atk-rows"></tbody>
          </table>
        </div>
        <p class="hint" style="max-width:68ch;margin-top:14px"><b>Cara membaca tabel:</b> BER = 0 berarti watermark 100% utuh; BER mendekati 0,5 berarti bit acak (watermark hancur). Karena LSB menyimpan data di bit paling rapuh (terendah), serangan yang mengubah seluruh piksel seperti kompresi JPEG atau rotasi akan merusak LSB — sifat ini justru membuat LSB cocok sebagai <i>fragile watermark</i> untuk mendeteksi manipulasi. Sementara pada gangguan bintik ringan (misal Salt &amp; Pepper 1–5% bila logo cukup tebal), operasi morfologi dapat membersihkan bintik error dan menaikkan nilai NC.</p>
      </div>
    </div>
  </div>
</section>

<!-- TAB 4: GALERI CITRA -->
<section class="page" id="p-gallery">
  <header><h2>Galeri citra</h2><p>Jelajahi folder gambar di komputer Anda, lalu kirim langsung ke tab Sisipkan sebagai citra host atau logo watermark.</p></header>
  <div class="panel">
    <div style="display:flex;gap:10px;margin-bottom:16px"><input type="text" id="folder-path" aria-label="Path folder"><button class="btn" id="btn-scan" style="width:auto;white-space:nowrap">Pindai folder</button></div>
    <div class="work" style="grid-template-columns:1fr 1fr;gap:24px">
      <div><span class="lbl">Gambar ditemukan</span><div class="flist" id="flist"><p>Klik Pindai folder untuk memuat daftar.</p></div></div>
      <div><span class="lbl">Pratinjau</span><div class="prev"><img id="g-img" alt="Pratinjau gambar terpilih"><span id="g-name">Pilih satu gambar dari daftar</span></div>
        <div style="display:flex;gap:10px;margin-top:10px"><button class="btn ghost" id="btn-as-host" type="button">Jadikan Citra Host</button><button class="btn ghost" id="btn-as-wm" type="button">Jadikan Logo Watermark</button></div></div>
    </div>
  </div>
</section>

<!-- TAB 5: PANDUAN AWAM -->
<section class="page" id="p-guide">
  <header>
    <h2>Panduan &amp; Penjelasan Untuk Orang Awam</h2>
    <p>Ringkasan sederhana tentang apa yang dilakukan program ini, bagaimana cara kerjanya, bagaimana membuktikan foto Anda dicuri atau diedit, serta kelebihan dan keterbatasannya.</p>
  </header>

  <div class="panel card-gap">
    <h3>1. Apa Fungsi Utama Program &amp; Watermarking Tak Terlihat (Invisible)?</h3>
    <p style="font-size:14.5px;margin-bottom:10px">Bayangkan Anda seorang fotografer atau desainer yang ingin membagikan karya di internet. Kalau Anda menempel tulisan hak cipta besar di tengah gambar, gambar jadi jelek dan mudah dipotong. Program ini menanamkan <b>tanda air tak terlihat (invisible watermark)</b> — seperti stempel rahasia yang disembunyikan di dalam jutaan titik warna (piksel) gambar.</p>
    <div class="step-flow">
      <div class="step-box"><b>1. Menyiapkan Logo</b><span>Logo/teks pemilik diubah menjadi gambar hitam-putih tegas (biner Otsu).</span></div>
      <div class="step-box"><b>2. Operasi Morfologi</b><span>Logo dirapikan/ditebalkan (<i>Closing</i>, <i>Opening</i>, atau <i>Dilasi</i>) agar strukturnya kokoh dan bebas bintik.</span></div>
      <div class="step-box"><b>3. Sisipkan ke LSB</b><span>Bit logo disebar acak memakai <i>Secret Key</i> ke bit paling tidak penting (LSB) warna piksel, sehingga mata tidak melihat perubahan.</span></div>
      <div class="step-box"><b>4. Kunci Bukti &amp; Cek</b><span>Sistem menghasilkan file PNG/BMP + sidik jari SHA-256. Pemilik bisa mengekstrak logo kapan saja tanpa butuh gambar mentah asli.</span></div>
    </div>
  </div>

  <div class="guide-grid">
    <div class="guide-card">
      <h3>2. Bagaimana Teknik Watermarking Ini Bekerja?</h3>
      <ul>
        <li><b>Steganografi LSB (Least Significant Bit):</b> Setiap titik warna merah, hijau, dan biru (RGB) terdiri dari 8 bit angka (0–255). Mengubah 1 bit paling kanan (LSB) hanya menggeser kecerahan warna sebesar ±1 poin — mata manusia tidak mungkin membedakannya (PSNR &gt; 50 dB).</li>
        <li><b>Pengacakan dengan Secret Key:</b> Posisi piksel tempat bit watermark ditanam diacak secara deterministik memakai kunci rahasia. Tanpa kunci yang sama, orang lain tidak tahu piksel mana yang berisi watermark.</li>
        <li><b>Peran Operasi Morfologi:</b> Sebelum disisipkan, morfologi (misalnya <i>Closing</i> atau <i>Dilasi</i>) menutup celah/lubang pada logo hasil binarisasi. Setelah diekstrak dari gambar yang terkena gangguan ringan, morfologi (<i>Opening + Closing</i>) membersihkan bintik noise sehingga logo kembali terbaca.</li>
      </ul>
    </div>

    <div class="guide-card">
      <h3>3. Bagaimana Cara Membuktikan Gambar Sudah Dimanipulasi / Diubah?</h3>
      <ol>
        <li><b>Cek Sidik Jari Digital (SHA-256):</b> File <code>watermark_metadata.json</code> menyimpan hash SHA-256 gambar ber-watermark asli. Jika seseorang mengubah <b>1 piksel saja</b>, mengompres ulang, atau mengedit warna, nilai SHA-256 berubah total (<i>Avalanche Effect</i>).</li>
        <li><b>Ekstrak Watermark Tersembunyi:</b> Masukkan Secret Key di tab <i>Ekstrak &amp; Cek Keaslian</i>. Jika gambar masih utuh (PNG/BMP asli), logo pemilik keluar 100% sempurna (<code>BER = 0</code>, <code>NC = 1.0</code>). Jika gambar sudah diedit atau dikompres, logo menjadi berbintik/rusak (<code>BER &gt; 0</code>) dan hash watermark (<code>wm_hash</code>) tidak lagi cocok.</li>
        <li><b>Peta Lokasi Manipulasi (Tamper Map):</b> Bila watermark acuan tersedia, program memetakan bit yang rusak kembali ke posisi piksel aslinya dan menandainya dengan warna merah — menunjukkan area mana yang telah dicoret atau dipotong.</li>
      </ol>
    </div>

    <div class="guide-card">
      <h3>4. Kelebihan Metode LSB + Morfologi</h3>
      <ul>
        <li><b>Tak Terlihat Mata (Imperceptibility Tinggi):</b> Pada <code>1 bit LSB</code>, nilai PSNR rata-rata di atas 50 dB dan SSIM mendekati 1.0000; gambar tampak identik dengan aslinya.</li>
        <li><b>Ekstraksi Blind:</b> Untuk mengambil kembali logo hak cipta, pemilik <b>tidak perlu menyimpan/mengunggah gambar asli sebelum di-watermark</b> — cukup citra stego dan Secret Key.</li>
        <li><b>Sangat Peka terhadap Manipulasi (Fragile Tamper Detection):</b> Perubahan sekecil apa pun langsung merusak bit LSB dan mengubah SHA-256, sangat berguna untuk membuktikan keaslian bukti digital.</li>
        <li><b>Ringan &amp; Cepat:</b> Proses penyisipan, morfologi, dan ekstraksi berjalan instan di komputer biasa tanpa GPU.</li>
      </ul>
    </div>

    <div class="guide-card">
      <h3>5. Kekurangan &amp; Batasan Metode (Penting Diketahui)</h3>
      <ul>
        <li><b>Rentan Kompresi Lossy (JPEG / WhatsApp / Media Sosial):</b> Jika gambar ber-watermark disimpan sebagai JPEG atau dikirim lewat aplikasi chat yang mengompres gambar otomatis, nilai piksel berubah dan bit LSB ikut hancur. <i>Solusi: distribusikan file asli dalam format lossless PNG atau BMP.</i></li>
        <li><b>Rentan Transformasi Geometris:</b> Memotong (<i>crop</i>), memutar (<i>rotate</i>), atau mengubah ukuran (<i>resize</i>) menggeser koordinat piksel sehingga kunci acak tidak lagi selaras. (Untuk tahan kompresi/rotasi berat, biasanya dipakai teknik domain frekuensi seperti DWT/DCT).</li>
        <li><b>Ketergantungan Parameter:</b> Pengekstrak harus memasukkan Secret Key, jumlah bit LSB, dan ukuran watermark yang tepat.</li>
      </ul>
    </div>
  </div>

  <div class="panel">
    <h3>6. Bagaimana Jika Gambar Dimanipulasi oleh AI?</h3>
    <ul style="padding-left:20px;display:flex;flex-direction:column;gap:6px;font-size:14px;color:#2C3831;line-height:1.6">
      <li><b>Edit AI Sebagian Area (<i>AI Inpainting / Hapus Objek / Generative Fill</i>):</b> Jika hasilnya disimpan lossless, hash SHA-256 langsung berubah, dan <b>Peta Lokasi Manipulasi</b> akan menandai area yang diubah AI dengan titik merah karena bit LSB di area tersebut rusak sementara area lain masih utuh.</li>
      <li><b>Regenerasi / <i>Upscale</i> / Filter AI Seluruh Gambar:</b> AI generatif menghitung ulang seluruh piksel sehingga seluruh bit LSB tertimpa (<code>BER ≈ 0,5</code>). Dalam skenario ini sistem <b>berhasil membuktikan bahwa gambar sudah tidak asli (terdeteksi manipulasi)</b>, namun logo kepemilikan tidak lagi bisa diekstrak. Untuk bertahan terhadap regenerasi AI penuh, dibutuhkan teknik domain frekuensi (DCT/DWT) atau <i>deep-learning watermarking</i>.</li>
    </ul>
  </div>
</section>
</main>
<div id="toasts" role="status" aria-live="polite"></div>

<script>
const $ = id => document.getElementById(id);
const S = {
  host: null, hostName: 'gambar', wm: null, stego: null, stegoOrig: null,
  stegoHash: '', wmHash: '', wmSrc: 'logo', wmShape: [96, 96],
  gPath: '', gFile: '', gImg: null
};

function toast(msg, kind){
  const t = document.createElement('div');
  t.className = 'toast ' + (kind || '');
  t.textContent = msg;
  $('toasts').appendChild(t);
  setTimeout(() => t.remove(), 4500);
}
function busy(btn, on){ btn.disabled = on; btn.classList.toggle('busy', on); }
function show(id, on){ $(id).hidden = !on; }

/* Navigasi */
function go(tab){
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('on', p.id === 'p-' + tab));
  document.querySelectorAll('.nav button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === tab));
  window.scrollTo({top:0});
}
document.querySelectorAll('.nav button').forEach(b => b.onclick = () => go(b.dataset.tab));

/* Segmented control */
function seg(id, cb){
  const el = $(id);
  el.querySelectorAll('button').forEach(b => b.onclick = () => {
    el.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b));
    cb(b.dataset.v);
  });
}
seg('wm-src', v => { S.wmSrc = v; $('wm-logo').hidden = v !== 'logo'; $('wm-txt').hidden = v !== 'text'; });

/* Drop zone + pratinjau */
function bindDrop(zoneId, inputId, thumbId, onChange){
  const z = $(zoneId), inp = $(inputId);
  ['dragenter','dragover'].forEach(e => z.addEventListener(e, ev => { ev.preventDefault(); z.classList.add('over'); }));
  ['dragleave','drop'].forEach(e => z.addEventListener(e, () => z.classList.remove('over')));
  z.addEventListener('drop', ev => {
    ev.preventDefault();
    if (ev.dataTransfer.files.length){
      inp.files = ev.dataTransfer.files;
      inp.dispatchEvent(new Event('change'));
    }
  });
  inp.addEventListener('change', () => {
    const f = inp.files[0]; if (!f) return;
    if (thumbId){
      const r = new FileReader();
      r.onload = e => { const im = $(thumbId); im.src = e.target.result; im.style.display = 'block'; z.classList.add('has'); };
      r.readAsDataURL(f);
    }
    if (onChange) onChange();
  });
}
function setThumb(thumbId, zoneId, src){
  const im = $(thumbId);
  im.src = src; im.style.display = 'block';
  $(zoneId).classList.add('has');
}
bindDrop('host-drop','host-file','host-thumb', () => {
  S.host = null;
  const f = $('host-file').files[0];
  S.hostName = f ? f.name.replace(/\.[^.]+$/, '') : 'gambar';
});
bindDrop('wm-drop','wm-file','wm-thumb', () => S.wm = null);
bindDrop('ext-drop','ext-file','ext-thumb', () => { S.stego = null; S.stegoOrig = null; });
bindDrop('atk-drop','atk-file','atk-thumb');

async function api(url, opts){
  const r = await fetch(url, opts);
  let d = {};
  try { d = await r.json(); } catch(e){}
  if (!r.ok || d.error) throw new Error(d.error || ('Server menjawab ' + r.status));
  return d;
}

/* Host bawaan */
$('btn-default-host').onclick = async () => {
  try {
    const d = await api('/api/use-default-host');
    S.host = d.image; S.hostName = 'zohShia'; $('host-file').value = '';
    setThumb('host-thumb','host-drop', d.image);
    toast('Host bawaan siap dipakai','ok');
  } catch(e){
    toast('Host bawaan tidak ditemukan. Silakan unggah gambar sendiri.','err');
  }
};

/* Viewer Sisipkan */
const stageImgs = ['v-stego','v-host','v-diff'];
function setView(mode){
  const st = $('stage'), mc = $('morph-cmp');
  st.hidden = mode === 'wm';
  mc.classList.toggle('show', mode === 'wm');
  st.classList.toggle('cmp', mode === 'cmp');
  $('slider').classList.toggle('show', mode === 'cmp');
  stageImgs.forEach(i => $(i).classList.remove('show'));
  if (mode === 'cmp'){
    $('v-stego').classList.add('show'); $('v-host').classList.add('show');
    $('vcap').textContent = 'Geser untuk membandingkan host asli (kiri) dan hasil ber-watermark (kanan)';
  } else if (mode === 'diff'){
    $('v-diff').classList.add('show');
    $('vcap').textContent = 'Selisih piksel diperbesar 20×. Titik terang menunjukkan piksel yang menyimpan bit watermark';
  } else if (mode === 'wm'){
    $('vcap').textContent = 'Perbandingan watermark biner sebelum dan sesudah operasi morfologi';
  }
}
seg('vmode', setView);
$('slider').oninput = e => $('stage').style.setProperty('--pos', e.target.value + '%');

function verdict(p){ return p >= 40 ? 'Tak terlihat mata' : p >= 30 ? 'Perubahan tipis' : 'Mulai terlihat'; }

$('btn-embed').onclick = async () => {
  const fd = new FormData(), hf = $('host-file').files[0], wf = $('wm-file').files[0];
  if (hf) fd.append('host_file', hf);
  else if (S.host) fd.append('host_base64', S.host);
  else { toast('Pilih citra host terlebih dahulu, atau klik "Pakai host bawaan".','err'); return; }

  if (S.wmSrc === 'logo'){
    if (wf) fd.append('wm_file', wf);
    else if (S.wm) fd.append('wm_base64', S.wm);
    else { toast('Unggah logo watermark, atau pilih Teks / Logo bawaan.','err'); return; }
  } else if (S.wmSrc === 'text'){
    const t = $('wm-text').value.trim();
    if (!t){ toast('Isi teks watermark terlebih dahulu.','err'); return; }
    fd.append('wm_text', t);
  }
  fd.append('host_size', $('host-size').value);
  fd.append('morph', $('wm-morph').value);
  fd.append('ksize', $('wm-ksize').value);
  fd.append('key', $('embed-key').value.trim() || '20260511');
  fd.append('n_lsb', $('embed-nlsb').value);

  const b = $('btn-embed'); busy(b, true);
  try {
    const d = await api('/api/embed', {method:'POST', body:fd});
    show('embed-empty', false); show('embed-result', true);
    const m = d.metrics, p = m['PSNR(dB)'];
    $('m-psnr').textContent = p; $('m-psnr-v').textContent = verdict(p);
    $('m-ssim').textContent = m['SSIM'];
    $('m-ssim-v').textContent = m['SSIM'] >= 0.999 ? 'Sangat identik' : 'Cukup mirip';
    $('m-mse').textContent = m['MSE'];
    const sh = d.meta.wm_shape; S.wmShape = sh;
    const totalBits = sh[0] * sh[1];
    $('m-bits').textContent = totalBits.toLocaleString('id-ID');
    $('m-cap-v').textContent = d.capacity_pct + '% kapasitas LSB';

    $('v-host').src = d.host_preview;
    $('v-stego').src = d.stego_preview;
    $('v-diff').src = d.diff_preview;
    $('v-wm-raw').src = d.wm_raw_preview;
    $('v-wm-morph').src = d.wm_preview;
    $('wm-raw-stat').textContent = d.wm_raw_ones.toLocaleString('id-ID') + ' piksel putih';
    $('wm-morph-lbl').textContent = $('wm-morph').selectedOptions[0].text.split(' (')[0];
    $('wm-morph-stat').textContent = d.wm_final_ones.toLocaleString('id-ID') + ' piksel putih (' + d.wm_morph_changed + ' bit berubah)';

    $('m-hash').textContent = d.meta.stego_hash;
    const baseName = (S.hostName || 'gambar').replace(/[^a-zA-Z0-9_-]+/g, '_') || 'gambar';
    $('dl-png').href = d.dl_png; $('dl-png').download = baseName + '_watermarked.png';
    $('dl-bmp').href = d.dl_bmp; $('dl-bmp').download = baseName + '_watermarked.bmp';
    $('dl-meta').href = d.dl_meta; $('dl-meta').download = baseName + '_metadata_hakcipta.json';

    S.stego = d.stego_preview;
    S.stegoOrig = d.stego_preview;
    S.stegoHash = d.meta.stego_hash;
    S.wmHash = d.meta.wm_hash;

    // Sinkronkan parameter ke tab Ekstrak dan Uji Ketahanan
    $('ext-key').value = $('embed-key').value.trim() || '20260511';
    $('ext-nlsb').value = $('embed-nlsb').value;
    $('ext-wm-h').value = sh[0]; $('ext-wm-w').value = sh[1];
    $('atk-key').value = $('ext-key').value;
    $('atk-nlsb').value = $('ext-nlsb').value;

    document.querySelector('#vmode button[data-v=cmp]').click();
    refreshStatus();
    toast('Watermark berhasil disisipkan secara tak terlihat','ok');
  } catch(e){ toast('Gagal menyisipkan: ' + e.message, 'err'); }
  busy(b, false);
};

$('btn-copy').onclick = () => navigator.clipboard.writeText($('m-hash').textContent).then(() => toast('Hash SHA-256 disalin','ok'));
$('btn-to-extract').onclick = () => {
  useStego();
  if (S.stegoHash) $('ext-expected-hash').value = S.stegoHash;
  if (S.wmHash) $('ext-expected-wm-hash').value = S.wmHash;
  go('extract');
};

/* Ekstrak & Cek Keaslian */
function useStego(){
  if (!S.stegoOrig && !S.stego){ toast('Belum ada stego. Jalankan penyisipan dulu atau unggah file.','err'); return; }
  S.stego = S.stegoOrig || S.stego;
  $('ext-file').value = '';
  setThumb('ext-thumb','ext-drop', S.stego);
}
$('btn-cur-stego').onclick = () => {
  useStego();
  if (S.stegoHash) $('ext-expected-hash').value = S.stegoHash;
  if (S.wmHash) $('ext-expected-wm-hash').value = S.wmHash;
};
$('btn-paste-hash').onclick = () => {
  if (S.stegoHash){
    $('ext-expected-hash').value = S.stegoHash;
    $('ext-expected-wm-hash').value = S.wmHash || '';
    toast('Hash referensi dari sesi ini dimasukkan', 'ok');
  } else {
    toast('Belum ada hasil penyisipan di sesi ini. Unggah Metadata JSON atau tempel hash manual.', 'err');
  }
};

/* Muat Metadata JSON */
$('meta-file').addEventListener('change', async () => {
  const f = $('meta-file').files[0]; if (!f) return;
  try {
    const meta = JSON.parse(await f.text());
    if (meta.stego_hash) $('ext-expected-hash').value = meta.stego_hash;
    if (meta.wm_hash) $('ext-expected-wm-hash').value = meta.wm_hash;
    if (meta.n_lsb) $('ext-nlsb').value = String(meta.n_lsb);
    if (Array.isArray(meta.wm_shape) && meta.wm_shape.length === 2){
      $('ext-wm-h').value = meta.wm_shape[0];
      $('ext-wm-w').value = meta.wm_shape[1];
    }
    toast('Metadata JSON dimuat! Masukkan Secret Key Anda lalu periksa.', 'ok');
  } catch(e){
    toast('File JSON tidak valid: ' + e.message, 'err');
  }
});

async function runExtract(){
  const fd = new FormData(), f = $('ext-file').files[0];
  if (f) fd.append('stego_file', f);
  else if (S.stego) fd.append('stego_base64', S.stego);
  else { toast('Unggah citra atau pakai hasil dari tab Sisipkan.','err'); return; }

  fd.append('key', $('ext-key').value.trim() || '20260511');
  fd.append('n_lsb', $('ext-nlsb').value);
  fd.append('wm_w', $('ext-wm-w').value);
  fd.append('wm_h', $('ext-wm-h').value);
  fd.append('morph', $('ext-morph').value);
  fd.append('ksize', $('ext-ksize').value);
  fd.append('expected_hash', $('ext-expected-hash').value.trim());
  fd.append('expected_wm_hash', $('ext-expected-wm-hash').value.trim());

  const b = $('btn-extract'); busy(b, true);
  try {
    const d = await api('/api/extract', {method:'POST', body:fd});
    show('ext-empty', false); show('ext-result', true);

    $('hc-found').textContent = d.found_hash;
    if (d.has_expected){
      $('hc-exp-wrap').hidden = false;
      $('hc-exp').textContent = d.expected_hash;
    } else {
      $('hc-exp-wrap').hidden = true;
    }

    if (d.has_expected_wm){
      $('hc-wm-wrap').hidden = false;
      $('hc-wm-status').textContent = d.wm_hash_match
        ? 'COCOK — bit watermark 100% identik dengan aslinya'
        : 'TIDAK COCOK — watermark rusak/berubah atau Secret Key/parameter berbeda';
      $('hc-wm-status').style.color = d.wm_hash_match ? 'var(--ok)' : 'var(--bad)';
    } else {
      $('hc-wm-wrap').hidden = true;
    }

    const v = d.verification, vc = d.verification_clean;
    const badge = $('hc-badge'), sum = $('hc-summary');

    if (d.has_expected && d.is_match){
      badge.textContent = '100% Asli & Tidak Dimanipulasi';
      badge.className = 'badge';
      sum.textContent = 'Sidik jari SHA-256 citra cocok sempurna. Tidak ada 1 bit pun yang berubah sejak watermark disisipkan.';
    } else if (d.has_expected && !d.is_match){
      badge.textContent = 'Terdeteksi Manipulasi / Perubahan!';
      badge.className = 'badge bad';
      sum.textContent = 'Peringatan: Hash SHA-256 citra TIDAK cocok! Gambar telah diedit, dikompres ulang (mis. JPEG/WhatsApp), dipotong, atau diubah pikselnya.';
    } else if (v){
      if (v.BER === 0){
        badge.textContent = 'Watermark Utuh 100% (Cocok dengan Acuan)';
        badge.className = 'badge';
        sum.textContent = 'Logo/teks watermark berhasil diekstrak tanpa cacat sedikit pun (BER = 0), membuktikan gambar asli dan milik pemegang Secret Key.';
      } else if (v.BER < 0.2){
        badge.textContent = 'Terindikasi Perubahan Ringan';
        badge.className = 'badge warn';
        sum.textContent = 'Watermark masih terlihat tetapi terdapat kerusakan bit (' + v.n_error + ' dari ' + v.n_total + ' bit berbeda). Kemungkinan ada pengeditan ringan atau noise.';
      } else {
        badge.textContent = 'Manipulasi Berat / Kunci Tidak Cocok';
        badge.className = 'badge bad';
        sum.textContent = 'Watermark rusak berat atau berupa noise acak. Gambar kemungkinan sudah dikompres/diedit berat, atau Secret Key/parameter tidak sesuai.';
      }
    } else {
      badge.textContent = 'Ekstraksi Selesai';
      badge.className = 'badge';
      sum.textContent = 'Lihat gambar watermark hasil ekstraksi di bawah. Untuk pembuktian keaslian bit-demi-bit otomatis, masukkan SHA-256 referensi atau Metadata JSON.';
    }

    $('img-extracted').src = d.extracted_preview;
    $('img-cleaned').src = d.cleaned_preview;
    $('ext-clean-box').hidden = $('ext-morph').value === 'raw';

    const bd = $('e-badge');
    $('ext-metrics').style.display = v ? 'grid' : 'none';
    if (v){
      $('e-ber').textContent = v.BER;
      $('e-ber-v').textContent = (v.BER * 100).toFixed(2) + '% bit salah';
      $('e-nc').textContent = v.NC;
      $('e-nc-v').textContent = v.NC >= 0.95 ? 'Sangat jelas' : v.NC >= 0.7 ? 'Cukup terbaca' : 'Rusak/acak';
      const ok = v.BER === 0;
      bd.textContent = ok ? 'Watermark identik (0 bit salah)' : v.n_error + ' dari ' + v.n_total + ' bit berbeda';
      bd.className = 'badge' + (ok ? '' : ' bad');
      $('e-note').textContent = ok
        ? 'Kepemilikan terbukti: Secret Key, jumlah bit LSB, dan ukuran cocok.'
        : 'Jika gambar tidak dimanipulasi, periksa Secret Key, jumlah bit LSB, dan ukuran watermark.';
      $('e-clean-note').textContent = (vc && $('ext-morph').value !== 'raw')
        ? ('Setelah pembersihan morfologi: BER ' + vc.BER + ', NC ' + vc.NC +
           (v.BER >= 0.35 ? ' (watermark sudah terlalu rusak/acak sehingga morfologi tidak bisa memulihkannya).'
            : vc.NC > v.NC ? ' (morfologi berhasil membersihkan noise dan menaikkan kemiripan NC!).'
            : ' (hasil mentah sudah optimal atau goresan tipis ikut tergerus).'))
        : '';
    } else {
      bd.textContent = 'Ekstraksi selesai'; bd.className = 'badge';
      $('e-note').textContent = 'Belum ada watermark acuan tersimpan di server. Jika logo terbaca jelas, kepemilikan terbukti.';
      $('e-clean-note').textContent = 'Bandingkan visual hasil mentah dengan hasil setelah pembersihan morfologi.';
    }

    if (d.tamper_map_preview){
      show('tamper-map-card', true);
      $('img-tamper-map').src = d.tamper_map_preview;
      $('tamper-map-note').textContent = 'Titik/area merah menandai ' + d.tamper_bad_pixels.toLocaleString('id-ID') +
        ' piksel tempat bit watermark mengalami kerusakan dibanding acuan.';
    } else {
      show('tamper-map-card', false);
    }
  } catch(e){ toast('Gagal memeriksa: ' + e.message, 'err'); }
  busy(b, false);
}
$('btn-extract').onclick = runExtract;

async function simulateTamper(kind){
  const fd = new FormData(), f = $('ext-file').files[0];
  if (f) fd.append('image_file', f);
  else if (S.stegoOrig || S.stego) fd.append('image_base64', S.stegoOrig || S.stego);
  else { toast('Sisipkan atau unggah citra stego terlebih dahulu.','err'); return; }
  fd.append('kind', kind);
  try {
    const d = await api('/api/simulate-tamper', {method:'POST', body:fd});
    S.stego = d.tampered_image;
    $('ext-file').value = '';
    setThumb('ext-thumb','ext-drop', S.stego);
    toast(d.label + ' diterapkan — menjalankan pemeriksaan...', 'ok');
    await runExtract();
  } catch(e){ toast('Gagal simulasi: ' + e.message, 'err'); }
}
$('btn-sim-1px').onclick = () => simulateTamper('pixel_1');
$('btn-sim-edit').onclick = () => simulateTamper('area_edit');
$('btn-sim-jpeg').onclick = () => simulateTamper('jpeg_80');
$('btn-sim-reset').onclick = () => {
  if (!S.stegoOrig){ toast('Belum ada stego asli dari tab Sisipkan.','err'); return; }
  S.stego = S.stegoOrig;
  $('ext-file').value = '';
  setThumb('ext-thumb','ext-drop', S.stego);
  toast('Citra dikembalikan ke stego asli', 'ok');
  runExtract();
};

/* Uji ketahanan */
$('btn-atk-cur').onclick = () => {
  if (!S.stegoOrig && !S.stego){ toast('Belum ada stego. Jalankan penyisipan dulu atau unggah file.','err'); return; }
  $('atk-file').value = ''; setThumb('atk-thumb','atk-drop', S.stegoOrig || S.stego);
};
$('btn-attack').onclick = async () => {
  const fd = new FormData(), f = $('atk-file').files[0];
  if (f) fd.append('stego_file', f);
  else if (S.stegoOrig || S.stego) fd.append('stego_base64', S.stegoOrig || S.stego);
  else { toast('Unggah citra stego atau pakai hasil dari tab Sisipkan.','err'); return; }

  fd.append('key', $('atk-key').value.trim() || '20260511');
  fd.append('n_lsb', $('atk-nlsb').value);
  fd.append('morph', $('atk-morph').value);
  fd.append('ksize', $('atk-ksize').value);

  const b = $('btn-attack'); busy(b, true);
  try {
    const d = await api('/api/attack', {method:'POST', body:fd});
    show('atk-empty', false); show('atk-result', true);
    const tests = d.results.filter(r => !r.control);
    const ok = tests.filter(r => r.BER <= 0.01).length;
    const ok2 = tests.filter(r => r.BER_clean <= 0.01).length;
    $('atk-sum').textContent = ok + ' dari ' + tests.length + ' serangan bertahan penuh (' + ok2 + ' setelah pembersihan morfologi)';
    $('atk-rows').innerHTML = d.results.map(r => {
      const st = r.BER <= 0.01 ? ['Bertahan',''] : r.BER < 0.2 ? ['Rusak sebagian','warn'] : ['Rusak berat / Hilang','bad'];
      return '<tr class="' + (r.control ? 'ctl' : '') + '"><td><b>' + r.label + '</b></td><td>' +
        (r.psnr === null ? '–' : r.psnr) + '</td><td>' + r.BER + '</td><td>' + r.NC +
        '</td><td><img src="' + r.extracted + '" alt=""></td><td>' + r.BER_clean + '</td><td>' +
        r.NC_clean + '</td><td><img src="' + r.extracted_clean + '" alt=""></td><td><span class="badge ' +
        st[1] + '">' + st[0] + '</span></td></tr>';
    }).join('');
  } catch(e){ toast('Gagal menguji: ' + e.message, 'err'); }
  busy(b, false);
};

/* Galeri */
async function scan(){
  const path = $('folder-path').value, box = $('flist');
  try {
    const d = await api('/api/list-folder?path=' + encodeURIComponent(path));
    S.gPath = path; box.innerHTML = '';
    if (!d.files.length){ box.innerHTML = '<p>Tidak ada gambar di folder ini.</p>'; return; }
    d.files.forEach(fn => {
      const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-pressed','false'); b.textContent = fn;
      b.onclick = () => pick(fn, b); box.appendChild(b);
    });
  } catch(e){ box.innerHTML = '<p>Folder tidak ditemukan. Periksa path di atas.</p>'; }
}
async function pick(fn, el){
  document.querySelectorAll('#flist button').forEach(x => x.setAttribute('aria-pressed','false'));
  el.setAttribute('aria-pressed','true'); S.gFile = fn; $('g-name').textContent = fn;
  try {
    const sep = S.gPath.includes('/') ? '/' : '\\';
    const d = await api('/api/get-image?path=' + encodeURIComponent(S.gPath.replace(/[\\/]+$/,'') + sep + fn));
    const im = $('g-img'); im.src = d.image; im.style.display = 'block'; S.gImg = d.image;
  } catch(e){ toast('Gagal memuat gambar: ' + e.message, 'err'); }
}
$('btn-scan').onclick = scan;
$('btn-as-host').onclick = () => {
  if (!S.gImg){ toast('Pilih gambar dulu.','err'); return; }
  S.host = S.gImg; S.hostName = S.gFile.replace(/\.[^.]+$/, '') || 'gambar'; $('host-file').value = ''; setThumb('host-thumb','host-drop',S.gImg); go('embed'); toast(S.gFile + ' dipakai sebagai citra host','ok');
};
$('btn-as-wm').onclick = () => {
  if (!S.gImg){ toast('Pilih gambar dulu.','err'); return; }
  S.wm = S.gImg; $('wm-file').value = ''; setThumb('wm-thumb','wm-drop',S.gImg);
  document.querySelector('#wm-src button[data-v=logo]').click(); go('embed'); toast(S.gFile + ' dipakai sebagai logo watermark','ok');
};

/* Status sistem */
async function refreshStatus(){
  try {
    const s = await api('/api/status');
    if (!$('folder-path').value){ $('folder-path').value = s.image_dir; scan(); }
    $('chips').innerHTML = [
      ['Steganografi LSB + Morfologi', true],
      ['Folder citra bawaan', s.dir_ok],
      ['Watermark acuan tersimpan', s.has_ref]
    ].map(x => '<div class="chip ' + (x[1] ? 'on' : 'off') + '"><i></i>' + x[0] + '</div>').join('');
  } catch(e){}
}
refreshStatus();
</script>
</body>
</html>
"""

# ═════════════════════════════════════════════════════════════════════
#  HTTP REQUEST HANDLER
# ═════════════════════════════════════════════════════════════════════

class WatermarkStudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_json(self, data, status=200):
        body = json.dumps(data).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        params = urllib.parse.parse_qs(parsed.query)

        if path == '/' or path == '/index.html':
            body = HTML_PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        elif path == '/api/status':
            self.send_json({
                "image_dir": str(DEFAULT_IMG_DIR),
                "dir_ok": DEFAULT_IMG_DIR.is_dir(),
                "has_ref": get_reference_wm() is not None,
            })
            return

        elif path == '/api/use-default-host':
            host_path = DEFAULT_IMG_DIR / "zohShia.jpg"
            if host_path.exists():
                img = cv2.imread(str(host_path))
                if img is None:
                    self.send_json({"error": "Host default gagal dibaca."}, status=500)
                    return
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self.send_json({"image": img_to_base64_png(img_rgb)})
            else:
                self.send_json({"error": "Host default tidak ditemukan."}, status=404)
            return

        elif path == '/api/list-folder':
            folder_str = params.get('path', [''])[0]
            if not folder_str or not os.path.isdir(folder_str):
                self.send_json({"error": "Folder tidak ditemukan"}, status=400)
                return
            p = Path(folder_str)
            exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
            files = [f.name for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts]
            self.send_json({"files": sorted(files)})
            return

        elif path == '/api/get-image':
            img_path = params.get('path', [''])[0]
            if not img_path or not os.path.isfile(img_path):
                self.send_json({"error": "File gambar tidak ditemukan"}, status=404)
                return
            img = cv2.imread(img_path)
            if img is None:
                self.send_json({"error": "Gagal membaca gambar"}, status=400)
                return
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.send_json({"image": img_to_base64_png(img_rgb)})
            return

        elif path.startswith('/output/'):
            file_name = path[len('/output/'):]
            target = (OUTPUT_DIR / file_name).resolve()
            if OUTPUT_DIR.resolve() in target.parents and target.is_file():
                ext = target.suffix.lower()
                ctype = 'application/octet-stream'
                if ext == '.png': ctype = 'image/png'
                elif ext in ('.jpg', '.jpeg'): ctype = 'image/jpeg'
                elif ext == '.bmp': ctype = 'image/bmp'
                elif ext == '.json': ctype = 'application/json'

                with open(target, 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            self.send_response(404)
            self.end_headers()
            return

        self.send_response(404)
        self.end_headers()

    def parse_multipart(self):
        ctype = self.headers.get('Content-Type', '')
        if not ctype.startswith('multipart/form-data') or 'boundary=' not in ctype:
            return {}
        boundary_str = ctype.split('boundary=', 1)[1].split(';', 1)[0].strip().strip('"')
        boundary = boundary_str.encode('ascii', errors='ignore')
        content_len = int(self.headers.get('Content-Length', 0))
        raw_data = self.rfile.read(content_len)

        parts = raw_data.split(b'--' + boundary)
        fields = {}
        for part in parts:
            if not part or part in (b'--\r\n', b'--', b'\r\n'):
                continue
            if b'\r\n\r\n' in part:
                header_raw, body = part.split(b'\r\n\r\n', 1)
                if body.endswith(b'\r\n'):
                    body = body[:-2]
                headers_text = header_raw.decode('utf-8', errors='replace')
                name = None
                for line in headers_text.splitlines():
                    if 'Content-Disposition' in line:
                        for token in line.split(';'):
                            token = token.strip()
                            if token.startswith('name='):
                                name = token.split('=', 1)[1].strip('"\'')
                if name:
                    fields[name] = body
        return fields

    def _read_uploaded_rgb(self, fields, file_key, b64_key, label="gambar"):
        if file_key in fields and fields[file_key]:
            return decode_image_bytes(fields[file_key], label)
        if b64_key in fields and fields[b64_key]:
            b64 = fields[b64_key].decode('utf-8').split('base64,')[-1]
            raw = base64.b64decode(b64)
            return decode_image_bytes(raw, label)
        return None

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path

        if path == '/api/embed':
            try:
                fields = self.parse_multipart()
                host_rgb = self._read_uploaded_rgb(fields, 'host_file', 'host_base64', 'citra host')
                if host_rgb is None:
                    raise ValueError("Citra host belum dipilih. Unggah gambar atau klik 'Pakai host bawaan'.")

                size_mode = fields.get('host_size', b'512').decode('utf-8')
                host_rgb = resize_host_image(host_rgb, size_mode)

                wm_size = 96
                if 'wm_file' in fields and fields['wm_file']:
                    wm_raw = build_watermark_from_bytes(fields['wm_file'], wm_size)
                elif 'wm_text' in fields and fields['wm_text']:
                    text_str = fields['wm_text'].decode('utf-8')
                    wm_raw = build_watermark_from_text(text_str, wm_size)
                elif 'wm_base64' in fields and fields['wm_base64']:
                    b64 = fields['wm_base64'].decode('utf-8').split('base64,')[-1]
                    wm_raw = build_watermark_from_bytes(base64.b64decode(b64), wm_size)
                else:
                    wm_path = DEFAULT_IMG_DIR / "logo2.jpg"
                    wm_bgr = cv2.imread(str(wm_path), cv2.IMREAD_GRAYSCALE)
                    if wm_bgr is None:
                        raise ValueError("Logo bawaan tidak ditemukan. Silakan unggah logo atau pilih Teks.")
                    wm_bgr = cv2.resize(wm_bgr, (wm_size, wm_size), interpolation=cv2.INTER_AREA)
                    _, wm_raw = cv2.threshold(wm_bgr, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    wm_raw = wm_raw.astype(np.uint8)

                morph_op = fields.get('morph', b'close').decode('utf-8')
                ksize = int(fields.get('ksize', b'3').decode('utf-8'))
                wm_final = apply_morphology(wm_raw, morph_op, ksize)

                key_str = fields.get('key', b'20260511').decode('utf-8')
                key     = parse_secret_key(key_str)
                n_lsb   = max(1, min(4, int(fields.get('n_lsb', b'1').decode('utf-8'))))

                stego_rgb, meta = embed_lsb(host_rgb, wm_final, key=key, n_lsb=n_lsb)
                metrics = compute_quality(host_rgb, stego_rgb)

                # Hitung difference map dalam int32 agar tidak overflow uint8 saat n_lsb > 1
                diff = (np.abs(stego_rgb.astype(np.int32) - host_rgb.astype(np.int32)) * 20).clip(0, 255).astype(np.uint8)

                stego_png_path = OUTPUT_DIR / "stego.png"
                stego_bmp_path = OUTPUT_DIR / "stego.bmp"
                meta_path = OUTPUT_DIR / "watermark_metadata.json"

                cv2.imwrite(str(stego_png_path), cv2.cvtColor(stego_rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(stego_bmp_path), cv2.cvtColor(stego_rgb, cv2.COLOR_RGB2BGR))
                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump(meta, f, indent=2)

                set_reference_wm(wm_final)

                H, W, _ = host_rgb.shape
                capacity_pct = round((wm_final.size / (H * W * 3 * n_lsb)) * 100.0, 2)

                self.send_json({
                    "host_preview"    : img_to_base64_png(host_rgb),
                    "stego_preview"   : img_to_base64_png(stego_rgb),
                    "wm_raw_preview"  : img_to_base64_png(wm_raw, is_gray=True),
                    "wm_preview"      : img_to_base64_png(wm_final, is_gray=True),
                    "wm_raw_ones"     : int(np.sum(wm_raw > 0)),
                    "wm_final_ones"   : int(np.sum(wm_final > 0)),
                    "wm_morph_changed": int(np.sum(wm_raw != wm_final)),
                    "capacity_pct"    : capacity_pct,
                    "diff_preview"    : img_to_base64_png(diff),
                    "metrics"         : metrics,
                    "meta"            : meta,
                    "dl_png"          : "/output/stego.png",
                    "dl_bmp"          : "/output/stego.bmp",
                    "dl_meta"         : "/output/watermark_metadata.json",
                })
            except ValueError as e:
                self.send_json({"error": str(e)}, status=400)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)}, status=500)
            return

        elif path == '/api/extract':
            try:
                fields = self.parse_multipart()
                stego_rgb = self._read_uploaded_rgb(fields, 'stego_file', 'stego_base64', 'citra stego')
                if stego_rgb is None:
                    self.send_json({"error": "Tidak ada gambar stego yang diunggah."}, status=400)
                    return

                key_str = fields.get('key', b'20260511').decode('utf-8')
                key     = parse_secret_key(key_str)
                n_lsb   = max(1, min(4, int(fields.get('n_lsb', b'1').decode('utf-8'))))
                wm_w    = int(fields.get('wm_w', b'96').decode('utf-8'))
                wm_h    = int(fields.get('wm_h', b'96').decode('utf-8'))
                morph   = fields.get('morph', b'open_close').decode('utf-8')
                ksize   = int(fields.get('ksize', b'3').decode('utf-8'))

                wm_extracted = extract_lsb(stego_rgb, key=key, n_lsb=n_lsb, wm_shape=(wm_h, wm_w))
                wm_clean     = clean_extracted(wm_extracted, op=morph, ksize=ksize)

                found_hash       = compute_sha256(stego_rgb)
                expected_hash    = fields.get('expected_hash', b'').decode('utf-8').strip()
                expected_wm_hash = fields.get('expected_wm_hash', b'').decode('utf-8').strip()
                found_wm_hash    = compute_sha256(wm_extracted)

                res = {
                    "extracted_preview": img_to_base64_png(wm_extracted, is_gray=True),
                    "cleaned_preview"  : img_to_base64_png(wm_clean, is_gray=True),
                    "found_hash"       : found_hash,
                    "expected_hash"    : expected_hash,
                    "has_expected"     : bool(expected_hash),
                    "is_match"         : (found_hash.lower() == expected_hash.lower()) if expected_hash else False,
                    "found_wm_hash"    : found_wm_hash,
                    "has_expected_wm"  : bool(expected_wm_hash),
                    "wm_hash_match"    : (found_wm_hash.lower() == expected_wm_hash.lower()) if expected_wm_hash else False,
                }

                orig = get_reference_wm()
                if orig is not None and orig.shape == wm_extracted.shape:
                    ver = verify_watermark(orig, wm_extracted)
                    res["verification"]       = ver
                    res["verification_clean"] = verify_watermark(orig, wm_clean)
                    if ver["n_error"] > 0:
                        tmap, n_bad_px = build_tamper_map(stego_rgb, orig, wm_extracted, key, n_lsb)
                        res["tamper_map_preview"] = img_to_base64_png(tmap)
                        res["tamper_bad_pixels"]  = n_bad_px

                self.send_json(res)
            except ValueError as e:
                self.send_json({"error": str(e)}, status=400)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)}, status=500)
            return

        elif path == '/api/simulate-tamper':
            try:
                fields = self.parse_multipart()
                img_rgb = self._read_uploaded_rgb(fields, 'image_file', 'image_base64', 'citra')
                if img_rgb is None:
                    self.send_json({"error": "Tidak ada gambar untuk disimulasikan."}, status=400)
                    return

                kind = fields.get('kind', b'pixel_1').decode('utf-8')
                if kind == 'pixel_1':
                    tampered = apply_attack(img_rgb, 'pixel_1', 0)
                    label = "Simulasi ubah 1 piksel"
                elif kind == 'area_edit':
                    tampered = apply_attack(img_rgb, 'area_edit', 0)
                    label = "Simulasi edit/coret area"
                elif kind == 'jpeg_80':
                    tampered = apply_attack(img_rgb, 'jpeg', 80)
                    label = "Simulasi kompresi JPEG Q80"
                else:
                    tampered = img_rgb
                    label = "Tanpa perubahan"

                self.send_json({
                    "tampered_image": img_to_base64_png(tampered),
                    "label": label,
                })
            except ValueError as e:
                self.send_json({"error": str(e)}, status=400)
            except Exception as e:
                self.send_json({"error": str(e)}, status=500)
            return

        elif path == '/api/attack':
            try:
                fields = self.parse_multipart()
                stego_rgb = self._read_uploaded_rgb(fields, 'stego_file', 'stego_base64', 'citra stego')
                if stego_rgb is None:
                    self.send_json({"error": "Tidak ada gambar stego yang diunggah."}, status=400)
                    return

                orig = get_reference_wm()
                if orig is None:
                    raise ValueError("Sisipkan watermark di tab Sisipkan dulu agar ada watermark asli sebagai pembanding.")

                key_str = fields.get('key', b'20260511').decode('utf-8')
                key     = parse_secret_key(key_str)
                n_lsb   = max(1, min(4, int(fields.get('n_lsb', b'1').decode('utf-8'))))
                morph   = fields.get('morph', b'open_close').decode('utf-8')
                ksize   = int(fields.get('ksize', b'3').decode('utf-8'))

                results = []
                for name, param, label in ATTACK_SUITE:
                    attacked = apply_attack(stego_rgb, name, param)
                    ext   = extract_lsb(attacked, key=key, n_lsb=n_lsb, wm_shape=orig.shape)
                    ver   = verify_watermark(orig, ext)
                    ext_c = clean_extracted(ext, op=morph, ksize=ksize)
                    ver_c = verify_watermark(orig, ext_c)
                    mse   = float(np.mean((stego_rgb.astype(float) - attacked.astype(float)) ** 2))
                    results.append({
                        "label": label,
                        "psnr": None if mse == 0 else round(float(psnr(stego_rgb, attacked, data_range=255)), 2),
                        "BER": ver["BER"], "NC": ver["NC"],
                        "extracted": img_to_base64_png(ext, is_gray=True),
                        "BER_clean": ver_c["BER"], "NC_clean": ver_c["NC"],
                        "extracted_clean": img_to_base64_png(ext_c, is_gray=True),
                        "control": name == "none",
                    })
                self.send_json({"results": results})
            except ValueError as e:
                self.send_json({"error": str(e)}, status=400)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)}, status=500)
            return

        self.send_response(404)
        self.end_headers()

def run_server(port=5000):
    server = ThreadingHTTPServer(('127.0.0.1', port), WatermarkStudioHandler)
    print("============================================================", flush=True)
    print("Digital Watermarking Studio (LSB + Morfologi) Siap!", flush=True)
    print(f"Buka di browser: http://localhost:{port} atau http://127.0.0.1:{port}", flush=True)
    print("============================================================", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nMenutup server...", flush=True)
        server.server_close()

if __name__ == '__main__':
    run_server()
