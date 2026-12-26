from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"

# model class name -> (label shown in the UI, box colour)
CLASSES = {
    "hole": ("Hole", (29, 111, 224)),
    "edge-chipping": ("Edge chip", (217, 119, 6)),
    "line": ("Crack", (220, 38, 38)),
}


def load_model():
    return YOLO(str(MODEL_PATH))


def detect(model, image, conf=0.25, grid=3, line_conf=0.10):
    """Run the model on a grid x grid split (training used 3x3). grid=1 = whole image."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    found = []
    for row in range(grid):
        for col in range(grid):
            left, top = col * w // grid, row * h // grid
            tile = image.crop((left, top, (col + 1) * w // grid, (row + 1) * h // grid))
            result = model.predict(tile, conf=min(conf, line_conf), imgsz=640, verbose=False)[0]
            for b in result.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                kind = result.names[int(b.cls)]
                if float(b.conf) < (line_conf if kind == "line" else conf):
                    continue  # hairline cracks score low, so "line" has its own threshold
                found.append({"type": kind, "confidence": float(b.conf),
                              "box": (x1 + left, y1 + top, x2 + left, y2 + top)})
    return image, without_duplicates(found)


def without_duplicates(found):
    """Drop a box that mostly lies inside (or holds) a more confident box of the same type."""
    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    kept = []
    for f in sorted(found, key=lambda f: -f["confidence"]):
        a = f["box"]
        for k in kept:
            b = k["box"]
            shared = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
            if k["type"] == f["type"] and shared > 0.6 * min(area(a), area(b)):
                break
        else:
            kept.append(f)
    return kept


def draw(image, found, labels=True):
    """Mark each defect. The number on a box matches the row number in the table."""
    out = image.copy()
    d = ImageDraw.Draw(out)
    width = max(2, max(out.size) // 450)
    font = ImageFont.load_default(size=max(14, max(out.size) // 75))
    for f in found:
        x1, y1, x2, y2 = f["box"]
        color = CLASSES[f["type"]][1]
        d.rectangle((x1 - width, y1 - width, x2 + width, y2 + width), outline=color, width=width)
        if not labels:
            continue
        text = str(f["id"])
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        tw, th, pad = r - l, b - t, width * 2
        x = min(max(0, x1 - width), out.width - tw - 2 * pad)
        y = y1 - width - th - 2 * pad
        if y < 0:
            y = y2 + width
        d.rectangle((x, y, x + tw + 2 * pad, y + th + 2 * pad), fill=color)
        d.text((x + pad - l, y + pad - t), text, fill="white", font=font)
    return out
