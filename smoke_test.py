from pathlib import Path
import hashlib
import cv2
import numpy as np
from engine28 import Reader

root = Path(__file__).resolve().parent
for entry in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    digest, name = entry.split("  ", 1)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Checksum mismatch: {name}")

image = np.full((320, 960, 3), 255, dtype=np.uint8)
cv2.putText(image, "1234567890", (95, 195), cv2.FONT_HERSHEY_SIMPLEX,
            4, (0, 0, 0), 7, cv2.LINE_AA)
lines = Reader()(image, "accurate", 1280)
text = "".join(line["text"] for line in lines).replace(" ", "")
print("Recognized:", text)
if "1234567890" not in text:
    raise RuntimeError("Unexpected OCR output")
print("Checksums and CPU inference OK")
