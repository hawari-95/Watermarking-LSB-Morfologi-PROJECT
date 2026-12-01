import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

# ═════════════════════════════════════════════════════════════════════
#  UJI COBA VERIFIKASI HASH SHA-256 CITRA STEGO
# ═════════════════════════════════════════════════════════════════════

def compute_sha256_array(arr: np.ndarray) -> str:
    """Hitung hash SHA-256 dari array piksel citra."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

# 1. Path file stego dan Hash Referensi (dibaca dari metadata terbaru jika ada)
stego_path = "output/stego.png"
meta_path  = Path("output/watermark_metadata.json")
EXPECTED_HASH = "5b19555c8ad1d36c0e4b7ba081193ee52a0e3e0df9300be7115d2bef7998b3f9"
if meta_path.exists():
    try:
        EXPECTED_HASH = json.loads(meta_path.read_text(encoding="utf-8")).get("stego_hash", EXPECTED_HASH)
    except Exception:
        pass

print("=" * 70)
print("  UJI COBA VERIFIKASI KEASLIAN CITRA MENGGUNAKAN SHA-256")
print("=" * 70)

# 2. Muat Citra Stego Asli
img_bgr = cv2.imread(stego_path)
if img_bgr is None:
    print(f"❌ File tidak ditemukan: {stego_path}")
    exit(1)

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
hash_asli = compute_sha256_array(img_rgb)

print(f"\n[1] PENGUJIAN CITRA ASLI:")
print(f"  • Hash Referensi (Tercatat) : {EXPECTED_HASH}")
print(f"  • Hash Citra yang Dibaca     : {hash_asli}")

if hash_asli == EXPECTED_HASH:
    print("  • Status Verifikasi          : ✅ COCOK (MATCH)")
    print("  • Kesimpulan                 : Citra 100% Asli, belum pernah diedit.")
else:
    print("  • Status Verifikasi          : ❌ TIDAK COCOK (MISMATCH)")

# 3. Simulasi Manipulasi: Ubah HANYA 1 piksel saja (1 bit nilai piksel)
img_tampered = img_rgb.copy()
# Coba ubah nilai piksel paling pojok kiri atas sebesar 1 poin saja
img_tampered[0, 0, 0] = np.uint8((int(img_tampered[0, 0, 0]) + 1) % 256)
hash_tampered = compute_sha256_array(img_tampered)

print("\n" + "─" * 70)
print(f"[2] PENGUJIAN CITRA SETELAH DIMANIPULASI (Hanya 1 Piksel Diubah):")
print(f"  • Hash Referensi (Tercatat) : {EXPECTED_HASH}")
print(f"  • Hash Setelah Diedit 1 Px  : {hash_tampered}")

if hash_tampered == EXPECTED_HASH:
    print("  • Status Verifikasi          : ✅ COCOK")
else:
    print("  • Status Verifikasi          : ⚠️ MISMATCH / TIDAK COCOK!")
    print("  • Deteksi Tamper             : 🚨 CITRA TELAH DIMANIPULASI (TAMPERED)!")
    print("  • Penjelasan                 : Perubahan sekecil 1 piksel langsung mengubah")
    print("                                 seluruh hash SHA-256 secara drastis (Avalanche Effect).")

print("=" * 70)
