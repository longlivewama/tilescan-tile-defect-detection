"""Unknown-defect scan, built on the CARE-Core memory bank (adapted from care.py).

The tile surface is cut into sections and each section counts as one "image". Patterns that
recur in at least three sections form the memory of what a normal surface looks like, and
anything far from all of them is reported as unusual. No training and no labels are needed.
Features come from the backbone of best.pt, so nothing extra is downloaded.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SIZE, GRID = 320, 6          # each section is resized to SIZE px; GRID x GRID sections
LAYERS = (4, 6)              # backbone outputs at strides 8 and 16


# ---------------------------------------------------------------- CARE-Core (from care.py)
def nn_dist(q_all, mem, chunk=None):
    chunk = chunk or max(1024, int(4e7 // mem.shape[0]))
    m2 = (mem * mem).sum(1)
    dist, index = [], []
    for s in range(0, q_all.shape[0], chunk):
        q = q_all[s:s + chunk]
        d = (q * q).sum(1, keepdim=True) - 2 * q @ mem.T + m2[None]
        v, i = d.min(1)
        dist.append(v.clamp_min(0).sqrt())
        index.append(i)
    return torch.cat(dist), torch.cat(index)


def projector(dim, d=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(dim, d, generator=g) / np.sqrt(d)


def greedy_coreset(xp, n_select, seed=0):
    """Greedy k-centre coreset on already-projected features."""
    n = xp.shape[0]
    if n_select >= n:
        return torch.arange(n)
    g = torch.Generator().manual_seed(seed)
    xx = (xp * xp).sum(1)
    mind = torch.cdist(xp, xp[torch.randint(0, n, (10,), generator=g)]).min(1).values ** 2
    sel = []
    for _ in range(n_select):
        i = int(torch.argmax(mind))
        sel.append(i)
        mind = torch.minimum(mind, xx - 2 * (xp @ xp[i]) + xx[i])
    return torch.tensor(sel)


def build_care(feats, ratio=0.012, seed=0, s_min=3, rounds=2, tau_img=3.0):
    """feats: (sections, patches, dim). Returns the cleaned memory bank."""
    n, p, dim = feats.shape
    budget = max(1, int(ratio * n * p))
    x = feats.reshape(-1, dim)
    xp = x @ projector(dim, 128, seed + 3)
    img = np.repeat(np.arange(n), p)
    alive = np.ones(n * p, bool)

    def make_memory(mask):
        idx = np.where(mask)[0]
        return idx[greedy_coreset(xp[torch.as_tensor(idx)], budget, seed).numpy()]

    sel = make_memory(alive)
    for _ in range(rounds):                      # drop centres supported by < s_min sections
        a_idx = np.where(alive)[0]
        _, assign = nn_dist(xp[torch.as_tensor(a_idx)], xp[torch.as_tensor(sel)])
        assign = assign.numpy()
        pairs = np.unique(assign.astype(np.int64) * n + img[a_idx])
        weak = np.bincount(pairs // n, minlength=len(sel)) < s_min
        if not weak.any():
            break
        alive[a_idx[weak[assign]]] = False
        sel = make_memory(alive)
    d, _ = nn_dist(xp, xp[torch.as_tensor(sel)])  # drop whole sections that stay unexplained
    score = d.numpy().reshape(n, p).max(1)
    med = np.median(score)
    ok = (score - med) / (np.median(np.abs(score - med)) * 1.4826 + 1e-12) <= tau_img
    if (~ok).any():
        alive &= np.repeat(ok, p)
        sel = make_memory(alive)
    return x[torch.as_tensor(sel)]


# ---------------------------------------------------------------- photo -> anomaly map
def tile_mask(rgb):
    """The tile as a mask when it lies on a darker background, otherwise the whole photo."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    b = max(2, min(h, w) // 100)
    border = np.median(np.concatenate([gray[:b].ravel(), gray[-b:].ravel(),
                                       gray[:, :b].ravel(), gray[:, -b:].ravel()]))
    full = np.full_like(gray, 255)
    if np.median(gray[h // 4:3 * h // 4, w // 4:3 * w // 4]) - border < 40:
        return full
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return full
    big = max(contours, key=cv2.contourArea)
    if cv2.contourArea(big) < 0.3 * h * w:
        return full
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [big], -1, 255, -1)
    return mask


@torch.no_grad()
def features(net, batch):
    grabbed = {}
    hooks = [net.model[i].register_forward_hook(lambda m, a, o, i=i: grabbed.__setitem__(i, o)) for i in LAYERS]
    try:
        net(batch)
    finally:
        for h in hooks:
            h.remove()
    f2, f3 = (F.avg_pool2d(grabbed[i], 3, 1, 1) for i in LAYERS)
    f = torch.cat([f2, F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)], 1)
    b, c, h, w = f.shape
    return f.permute(0, 2, 3, 1).reshape(b, h * w, c // 2, 2).mean(-1), h


def anomaly_map(yolo, image):
    """Returns (z, mask): robust z-score of unusualness per pixel of a reduced copy of the photo."""
    scale = min(1.0, 1920 / max(image.size))
    small = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    rgb = np.asarray(small)
    mask = tile_mask(rgb)
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop, inside = rgb[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1]
    crop[inside == 0] = np.median(crop[inside > 0], axis=0)
    canvas = cv2.resize(crop, (SIZE * GRID, SIZE * GRID), interpolation=cv2.INTER_AREA)
    sections = np.stack([canvas[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE]
                         for r in range(GRID) for c in range(GRID)])
    net = yolo.model.float().eval()
    device = next(net.parameters()).device
    batch = torch.from_numpy(sections).permute(0, 3, 1, 2).float().to(device) / 255
    feats, side = [], 0
    for chunk in batch.split(6):
        f, side = features(net, chunk)
        feats.append(f.cpu())
    feats = torch.cat(feats)
    memory = build_care(feats)
    dist, _ = nn_dist(feats.reshape(-1, feats.shape[-1]), memory)
    grid = dist.reshape(GRID, GRID, side, side).permute(0, 2, 1, 3).reshape(GRID * side, GRID * side).numpy()
    score = np.zeros(mask.shape, np.float32)
    score[y0:y1, x0:x1] = cv2.GaussianBlur(cv2.resize(grid, (x1 - x0, y1 - y0)), (0, 0), max(2, (x1 - x0) / 400))
    margin = max(5, (x1 - x0) // 40) | 1          # edges belong to the edge-chip detector
    mask = cv2.erode(mask, np.ones((margin, margin), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    values = score[mask > 0]
    med = np.median(values)
    z = (score - med) / (np.median(np.abs(values - med)) * 1.4826 + 1e-6)
    z[mask == 0] = 0
    return z, mask


def unusual_spots(z, image_size, known, threshold=6.0, limit=8):
    """Boxes (in photo pixels) of unusual areas that the detector did not already mark."""
    h, w = z.shape
    sx, sy = image_size[0] / w, image_size[1] / h
    count, _, stats, _ = cv2.connectedComponentsWithStats((z > threshold).astype(np.uint8))
    spots = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < (w / 250) ** 2:
            continue
        box = (x * sx, y * sy, (x + bw) * sx, (y + bh) * sy)
        pad = 0.012 * image_size[0]
        if any(box[0] < b[2] + pad and box[2] > b[0] - pad and box[1] < b[3] + pad and box[3] > b[1] - pad
               for b in known):
            continue
        peak = float(z[y:y + bh, x:x + bw].max())
        spots.append({"box": box, "score": peak})
    return sorted(spots, key=lambda s: -s["score"])[:limit]


def heatmap(image, z, threshold=6.0):
    """Photo dimmed, with unusual areas glowing from dark red to yellow."""
    small = np.asarray(image.resize((z.shape[1], z.shape[0]), Image.LANCZOS))
    level = np.clip((z - threshold / 3) / (threshold * 1.5 - threshold / 3), 0, 1)
    colour = cv2.applyColorMap((level * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    alpha = (level ** 0.6)[..., None] * 0.9
    out = small * 0.45 * (1 - alpha) + colour * alpha
    return Image.fromarray(out.astype(np.uint8))
