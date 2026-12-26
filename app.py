import base64
import csv
import io
import json
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

import anomaly
from infer import CLASSES, detect, draw, load_model

ROOT = Path(__file__).parent
SAMPLES = sorted(p for p in (ROOT / "test_images").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
ORDER = ["line", "edge-chipping", "hole"]          # most serious first

# class -> (risk level, what can happen if installed, what to do)
RISK = {
    "line": ("High risk",
             "A crack can spread under foot traffic, impact or temperature change. Water can get through "
             "to the adhesive underneath and loosen the tile.",
             "Do not install it as it is. Replace it, or cut away the cracked part and use the sound piece."),
    "edge-chipping": ("Medium risk",
                      "A chipped edge can leave a visible gap or an uneven grout line, and the broken edge "
                      "can chip further.",
                      "Check whether grout will cover it. If not, turn it to a side that gets cut, or repair "
                      "it with a matching filler."),
    "hole": ("Low to medium risk",
             "A hole traps dirt and moisture and shows as a dark dot that is hard to clean, mostly on floors "
             "and in wet areas.",
             "Fill it with a matching resin or epoxy and let it cure before installing, or use the tile in "
             "a hidden spot."),
}

st.set_page_config(page_title="TileScan", page_icon=":material/grid_view:", layout="wide")

st.html("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 4rem;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stApp"] {
  background-color: #000;
  background-image:
    linear-gradient(rgba(255,255,255,.045) 2px, transparent 2px),
    linear-gradient(90deg, rgba(255,255,255,.045) 2px, transparent 2px);
  background-size: 180px 180px;
}
.strip {display: block; width: 100%; height: auto; margin-bottom: 18px;}
h1.title {font-size: 2.6rem; font-weight: 700; margin: 0; padding: 0; letter-spacing: -0.015em; color: #F5F5F4;}
.lead {color: #A8A29E; margin: 0 0 6px; font-size: 1.1rem;}
[data-testid="stFileUploaderDropzone"] {
  background: #0C0C0C; border: 2px solid #3A3835; border-radius: 6px; box-shadow: inset 0 0 0 8px #141414;
  padding: 36px 24px; min-height: 200px; transition: border-color .2s;
  flex-direction: column; justify-content: center; align-items: center; gap: 12px; text-align: center;
}
[data-testid="stFileUploaderDropzone"]:hover {border-color: #D6D3CD;}
[data-testid="stFileUploaderDropzone"]::before {
  content: "Drop a tile photo here"; font-size: 1.25rem; font-weight: 600; color: #F5F5F4;
}
.st-key-many [data-testid="stFileUploaderDropzone"]::before {content: "Drop several tile photos here";}
[data-testid="stFileUploaderDropzone"] > * {margin: 0;}
.verdict {border-radius: 6px; padding: 18px 22px; margin: 8px 0 4px; border: 1px solid; border-left-width: 6px;}
.verdict strong {display: block; font-size: 1.7rem; font-weight: 700;}
.verdict.fail {background: #1C0A0A; border-color: #B91C1C; color: #FCA5A5;}
.verdict.pass {background: #04150E; border-color: #047857; color: #6EE7B7;}
.counts {display: flex; flex-wrap: wrap; gap: 28px; margin: 14px 2px 6px;}
.counts span {display: inline-flex; align-items: center; gap: 8px; color: #D6D3CD;}
.counts b {font-size: 1.35rem; color: #FFF; font-variant-numeric: tabular-nums;}
.counts i {width: 12px; height: 12px; border-radius: 3px; display: inline-block;}
.risk {background: #0B0B0B; border: 1px solid #2A2826; border-top: 4px solid; border-radius: 6px;
       padding: 16px 18px 18px; margin-bottom: 14px;}
.risk h3 {margin: 0 0 10px; padding: 0; font-size: 1.25rem; color: #FFF;}
.risk h3 small {font-weight: 500; font-size: .95rem; margin-left: 10px;}
.risk .cols {display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px;}
.risk h4 {margin: 0 0 4px; padding: 0; font-size: .95rem; color: #A8A29E; font-weight: 600;}
.risk p {margin: 0; color: #EDEBE8; line-height: 1.55;}
.crops {display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px;}
.crops figure {margin: 0; width: 132px;}
.crops img {width: 132px; height: 132px; object-fit: cover; border-radius: 4px; display: block;}
.crops figcaption {color: #A8A29E; font-size: .85rem; margin-top: 3px; font-variant-numeric: tabular-nums;}
</style>
""")


def tile_strip():
    """Six marble tiles; three carry the defects the model looks for, each in its box colour."""
    veins = ["M8 40C50 55 70 20 120 48S160 90 182 82", "M0 120C40 95 90 140 130 110S170 70 184 74",
             "M30 0C45 40 100 60 96 100S130 150 150 160", "M0 30C60 20 80 90 140 96S175 130 184 150",
             "M10 160C40 120 30 80 80 66S150 40 170 0", "M0 90C50 70 100 100 184 30"]
    defects = {
        1: '<circle cx="96" cy="78" r="8" fill="#000"/><rect x="78" y="60" width="36" height="36" fill="none" stroke="#1D6FE0" stroke-width="3"/>',
        3: '<path d="M22 34l30 16 14 22 36 8 16 30 34 12" fill="none" stroke="#000" stroke-width="3.5"/>'
           '<rect x="14" y="26" width="146" height="104" fill="none" stroke="#DC2626" stroke-width="3"/>',
        5: '<path d="M184 0h-44l12 14 10-4 8 20 14 8z" fill="#000"/><rect x="134" y="3" width="47" height="42" fill="none" stroke="#D97706" stroke-width="3"/>',
    }
    tiles = "".join(
        f'<svg x="{i * 196}" y="0" width="184" height="160" viewBox="0 0 184 160">'
        f'<rect width="184" height="160" rx="3" fill="{"#D9D6D0" if i % 2 else "#CFCBC4"}"/>'
        f'<path d="{veins[i]}" fill="none" stroke="#8F8A82" stroke-width="1.4" opacity=".6"/>{defects.get(i, "")}</svg>'
        for i in range(6))
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1164 160">{tiles}</svg>'


@st.cache_resource(show_spinner="Loading the model...")
def model():
    return load_model()


@st.cache_data(show_spinner="Inspecting the tile...", max_entries=40)
def inspect(data, conf, grid, line_conf):
    image, found = detect(model(), Image.open(io.BytesIO(data)), conf, grid, line_conf)
    for number, f in enumerate(found, 1):
        f["id"] = number
    return image, found


@st.cache_data(show_spinner="Scanning the surface for anything unusual (about 10 seconds)...", max_entries=6)
def scan(data, conf, grid, line_conf):
    image, _ = inspect(data, conf, grid, line_conf)
    return anomaly.anomaly_map(model(), image)[0]


def jpeg(image, max_side=None, quality=88):
    if max_side and max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def data_uri(image, max_side=None):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg(image, max_side)).decode()


def compare(before, after):
    """Before and after on top of each other with a handle to drag between them."""
    w, h = before.size
    st.iframe(f"""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{{margin:0;background:transparent;font-family:system-ui,sans-serif}}
.w{{position:relative;max-width:820px;margin:0 auto;aspect-ratio:{w}/{h};--x:50%;user-select:none}}
img{{position:absolute;inset:0;width:100%;height:100%}}
.after{{clip-path:inset(0 0 0 var(--x))}}
.bar{{position:absolute;top:0;bottom:0;left:var(--x);width:3px;margin-left:-1.5px;background:#fff}}
.bar::after{{content:"\\2039  \\203A";white-space:pre;position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);
background:#fff;color:#000;border-radius:999px;padding:8px 14px;font-size:20px;font-weight:700}}
.tag{{position:absolute;top:10px;background:rgba(0,0,0,.8);color:#fff;padding:4px 10px;border-radius:4px;font-size:14px}}
input{{position:absolute;inset:0;width:100%;height:100%;opacity:0;margin:0;cursor:ew-resize;touch-action:pan-y}}
input:focus-visible+.bar{{background:#FBBF24}}
</style>
<div class="w" id="w">
<img src="{data_uri(before, 1500)}" alt="Original photo">
<img class="after" src="{data_uri(after, 1500)}" alt="Photo with defects marked">
<span class="tag" style="left:10px">Before</span><span class="tag" style="right:10px">After</span>
<input type="range" min="0" max="100" value="50" step="0.5" aria-label="Drag to compare before and after"
 oninput="document.getElementById('w').style.setProperty('--x', this.value + '%')">
<div class="bar"></div>
</div>""", height="content", alt="Before and after comparison")


def spotlight(image, found):
    """Everything goes dark except the defects."""
    out = image.point(lambda v: int(v * 0.16))
    d = ImageDraw.Draw(out)
    pad, width = max(8, max(image.size) // 160), max(2, max(image.size) // 500)
    for f in found:
        x1, y1, x2, y2 = f["box"]
        box = (max(0, int(x1) - pad), max(0, int(y1) - pad),
               min(image.width, int(x2) + pad), min(image.height, int(y2) + pad))
        out.paste(image.crop(box), box[:2])
        d.rectangle(box, outline=CLASSES[f["type"]][1], width=width)
    return out


def close_up(image, box, size=264):
    x1, y1, x2, y2 = box
    side = min(max((x2 - x1) * 1.5, (y2 - y1) * 1.5, max(image.size) / 26), min(image.size))
    left = min(max(0, (x1 + x2 - side) / 2), image.width - side)
    top = min(max(0, (y1 + y2 - side) / 2), image.height - side)
    return image.crop((int(left), int(top), int(left + side), int(top + side))).resize((size, size), Image.LANCZOS)


def risk_cards(image, found):
    st.subheader("If this tile is installed")
    for kind in ORDER:
        items = sorted((f for f in found if f["type"] == kind), key=lambda f: -f["confidence"])
        if not items:
            continue
        label, color = CLASSES[kind]
        level, happens, todo = RISK[kind]

        def figures(group):
            return "".join(
                f'<figure><img style="border:3px solid rgb{color}" src="{data_uri(close_up(image, f["box"]))}" '
                f'alt="{label} number {f["id"]}"><figcaption>No. {f["id"]}, {f["confidence"]:.0%} sure</figcaption></figure>'
                for f in group)

        st.html(f'<div class="risk" style="border-top-color:rgb{color}">'
                f'<h3>{label} ({len(items)})<small style="color:rgb{color}">{level}</small></h3>'
                f'<div class="cols"><div><h4>What can happen</h4><p>{happens}</p></div>'
                f'<div><h4>What to do</h4><p>{todo}</p></div></div>'
                f'<div class="crops">{figures(items[:6])}</div></div>')
        if len(items) > 6:
            with st.expander(f"Show the other {len(items) - 6}: {label.lower()}"):
                st.html(f'<div class="crops">{figures(items[6:])}</div>')
    st.caption("General guidance, not a quality standard. The model does not measure how deep a defect is.")


def judge(found, limits):
    """(accepted, reasons) under the limits set in the sidebar."""
    over = []
    for kind in ORDER:
        n = sum(f["type"] == kind for f in found)
        if n > limits[kind]:
            over.append(f"{n} {CLASSES[kind][0].lower()}{'s' if n != 1 else ''} (limit {limits[kind]})")
    return not over, over


def counts_html(found):
    return '<div class="counts">' + "".join(
        f'<span><i style="background:rgb{color}"></i><b>{sum(f["type"] == kind for f in found)}</b>{label}</span>'
        for kind, (label, color) in CLASSES.items()) + "</div>"


def defect_report(found):
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["no", "defect", "confidence", "x1", "y1", "x2", "y2", "risk", "action"])
    for f in found:
        writer.writerow([f["id"], CLASSES[f["type"]][0], f'{f["confidence"]:.3f}', *(round(v) for v in f["box"]),
                         RISK[f["type"]][0], RISK[f["type"]][2]])
    return text.getvalue()


def save_for_training(image, found, stem):
    """Photo plus the model's boxes in YOLO format, ready to be corrected and trained on."""
    images, labels = ROOT / "my_photos" / "images", ROOT / "my_photos" / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    name = f"{stem}_{int(time.time())}"
    image.save(images / f"{name}.jpg", quality=95)
    ids = {v: k for k, v in model().names.items()}
    lines = []
    for f in found:
        x1, y1, x2, y2 = f["box"]
        lines.append(f'{ids[f["type"]]} {(x1 + x2) / 2 / image.width:.6f} {(y1 + y2) / 2 / image.height:.6f} '
                     f'{(x2 - x1) / image.width:.6f} {(y2 - y1) / image.height:.6f}')
    (labels / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


with st.sidebar:
    st.header("Settings")
    conf = st.slider("Minimum confidence: holes and edge chips", 0.05, 0.90, 0.25, 0.05)
    line_conf = st.slider("Minimum confidence: cracks", 0.05, 0.90, 0.10, 0.05,
                          help="Thin cracks score low. A lower value finds more of them and raises more false alarms.")
    split = st.checkbox("Split into 3 × 3 sections", value=True,
                        help="Keep on for a photo of a whole tile. The model was trained on sections.")
    st.divider()
    st.subheader("Accept a tile with at most")
    limits = {kind: st.number_input(f"{CLASSES[kind][0]}s", 0, 100, 0, key=f"limit_{kind}") for kind in ORDER}
    st.divider()
    st.subheader("Model")
    st.markdown("YOLO11s, validation results")
    a, b = st.columns(2)
    a.metric("Precision", "68%")
    b.metric("Recall", "62%")
    a.metric("mAP50", "66%")
    if (ROOT / "test_metrics.json").exists():
        st.markdown("Test set, per defect")
        rows = json.loads((ROOT / "test_metrics.json").read_text())
        st.dataframe([{"Defect": CLASSES[r["class"]][0], "Precision": f'{r["precision"]:.0%}',
                       "Recall": f'{r["recall"]:.0%}', "mAP50": f'{r["map50"]:.0%}'} for r in rows], hide_index=True)
    st.caption("It misses some defects, especially faint cracks. Check important tiles by eye.")

grid = 3 if split else 1
strip = base64.b64encode(tile_strip().encode()).decode()
st.html(f'<img class="strip" alt="Six tiles with a hole, a crack and an edge chip marked" '
        f'src="data:image/svg+xml;base64,{strip}">'
        '<h1 class="title">TileScan</h1>'
        '<p class="lead">Find holes, edge chips and cracks, and see what they mean before the tile is laid.</p>')

mode = st.segmented_control("Mode", ["One tile", "Many tiles"], default="One tile",
                            label_visibility="collapsed") or "One tile"

# ------------------------------------------------------------------ many tiles
if mode == "Many tiles":
    uploads = st.file_uploader("Tile photos", type=TYPES, accept_multiple_files=True, key="many",
                               label_visibility="collapsed")
    if SAMPLES and st.button("Or try all the samples"):
        st.session_state.batch_samples = True
    if uploads:
        st.session_state.batch_samples = False
        photos = [(u.name, u.getvalue()) for u in uploads]
    elif st.session_state.get("batch_samples"):
        photos = [(p.name, p.read_bytes()) for p in SAMPLES]
    else:
        st.stop()

    results, progress = [], st.progress(0.0, "Inspecting...")
    for i, (name, data) in enumerate(photos, 1):
        try:
            image, found = inspect(data, conf, grid, line_conf)
        except (OSError, Image.DecompressionBombError):
            st.warning(f"{name} could not be read as an image and was skipped.")
            continue
        results.append((name, image, found, *judge(found, limits)))
        progress.progress(i / len(photos), f"Inspected {i} of {len(photos)}")
    progress.empty()
    if not results:
        st.stop()

    accepted = sum(r[3] for r in results)
    a, b, c = st.columns(3)
    a.metric("Tiles checked", len(results))
    b.metric("Accepted", accepted)
    c.metric("Rejected", len(results) - accepted)

    rows = [{"Photo": data_uri(draw(image, found, labels=False), 160), "File": name,
             "Decision": "Accept" if ok else "Reject",
             **{f"{CLASSES[k][0]}s": sum(f["type"] == k for f in found) for k in ORDER}}
            for name, image, found, ok, _ in results]
    st.dataframe(rows, hide_index=True, width="stretch", row_height=72,
                 column_config={"Photo": st.column_config.ImageColumn("Photo", width="small")})

    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["file", "decision", *(f"{CLASSES[k][0].lower()}s" for k in ORDER), "reason"])
    for name, _, found, ok, why in results:
        writer.writerow([name, "accept" if ok else "reject",
                         *(sum(f["type"] == k for f in found) for k in ORDER), "; ".join(why)])
    st.download_button("Download batch report", text.getvalue(), "tile_batch_report.csv", "text/csv")

    columns = st.columns(3)
    for i, (name, image, found, ok, _) in enumerate(results):
        columns[i % 3].image(jpeg(draw(image, found, labels=False), 800),
                             caption=f'{"Accepted" if ok else "Rejected"}: {name}', width="stretch")
    st.stop()


# ------------------------------------------------------------------ one tile
def use_upload():
    st.session_state.sample = None


upload = st.file_uploader("Tile photo", type=TYPES, key="one", label_visibility="collapsed", on_change=use_upload)

if SAMPLES:
    columns = st.columns([1.3] + [1] * len(SAMPLES) + [max(0.1, 5 - len(SAMPLES))], vertical_alignment="center")
    columns[0].markdown("Or try a sample")
    for number, (column, path) in enumerate(zip(columns[1:], SAMPLES), 1):
        if column.button(f"Sample {number}", key=path.name, width="stretch"):
            st.session_state.sample = str(path)

sample = st.session_state.get("sample")
if sample:
    data, name = Path(sample).read_bytes(), Path(sample).name
elif upload:
    data, name = upload.getvalue(), upload.name
else:
    st.stop()

try:
    image, found = inspect(data, conf, grid, line_conf)
except (OSError, Image.DecompressionBombError):
    st.error("This file could not be read as an image. Upload a JPG or PNG photo.")
    st.stop()

ok, why = judge(found, limits)
if ok:
    note = "No defects passed the confidence settings." if not found else "The defects found are within your limits."
    st.html(f'<div class="verdict pass" role="status"><strong>Accept</strong>{note} Check by eye before laying.</div>')
else:
    st.html(f'<div class="verdict fail" role="status"><strong>Reject</strong>{", ".join(why)}</div>')
st.html(counts_html(found))
if any(f["type"] == "line" for f in found):
    st.caption("A long crack is marked as several boxes, so the crack count is a count of boxes.")

left, right = st.columns([2, 3], vertical_alignment="bottom")
shown = left.pills("Show", list(CLASSES), selection_mode="multi", default=list(CLASSES),
                   format_func=lambda kind: CLASSES[kind][0])
view = right.segmented_control("View", ["Compare", "Marked", "Spotlight", "Anomaly"],
                               default="Compare") or "Compare"
visible = [f for f in found if f["type"] in shown]
marked = draw(image, visible)

_, stage, _ = st.columns([1, 6, 1])
with stage:
    if view == "Compare":
        compare(image, marked)
    elif view == "Spotlight":
        st.image(jpeg(spotlight(image, visible), 1400), width="stretch")
    elif view == "Marked":
        st.image(jpeg(marked, 1400), width="stretch")
    else:
        sensitivity = st.slider("Unusual-spot threshold", 4.0, 14.0, 8.0, 0.5,
                                help="Lower finds more and raises more false alarms.")
        z = scan(data, conf, grid, line_conf)
        spots = anomaly.unusual_spots(z, image.size, [f["box"] for f in found], sensitivity)
        heat = anomaly.heatmap(image, z, sensitivity)
        pen = ImageDraw.Draw(heat)
        sx, sy = heat.width / image.width, heat.height / image.height
        for s in spots:
            x1, y1, x2, y2 = s["box"]
            pen.rectangle((x1 * sx - 8, y1 * sy - 8, x2 * sx + 8, y2 * sy + 8), outline=(255, 255, 255), width=3)
        st.image(jpeg(heat, 1400), width="stretch")
        st.markdown(f"**{len(spots)} unusual spots the detector did not mark** (white boxes)")
        st.caption("Experimental. Built on the CARE-Core memory bank: it looks for anything unlike the rest of "
                   "this tile, so it can show defects the model was never taught. It cannot name them, it skips "
                   "the outer edge, and on veined or patterned marble it will raise false alarms.")

if visible:
    risk_cards(image, visible)
    with st.expander("Table of all defects"):
        st.dataframe(
            [{"No.": f["id"], "Defect": CLASSES[f["type"]][0], "Confidence": round(f["confidence"] * 100)}
             for f in visible],
            hide_index=True, width="stretch",
            column_config={"Confidence": st.column_config.ProgressColumn(
                "Confidence", format="%d%%", min_value=0, max_value=100, color="#D6D3CD")},
        )

stem = Path(name).stem
a, b, c = st.columns(3)
a.download_button("Download marked image", jpeg(marked, quality=92), f"{stem}_marked.jpg", "image/jpeg",
                  width="stretch")
b.download_button("Download report", defect_report(visible), f"{stem}_report.csv", "text/csv", width="stretch")
if c.button("Save for training", width="stretch",
            help="Keeps this photo and the model's boxes in my_photos. Correct the boxes before training."):
    save_for_training(image, found, stem)
    st.toast("Saved to my_photos. Correct the boxes before training on it.")
