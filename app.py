import os
import time

import cv2
import gradio as gr
import numpy as np
from PIL import Image as PILImage

# ─── Constants ────────────────────────────────────────────────────────────────
CLASS_NAMES    = {0: "blemish", 1: "dark_style_remains", 2: "gangrene", 3: "illness", 4: "mould"}
NUM_CLASSES    = len(CLASS_NAMES)
SEG_IMG_SIZE   = 640
CLF_IMG_SIZE   = (224, 224)
CONF_THRESH    = 0.25
IOU_THRESH     = 0.45
HEALTHY_THRESH = 0.5

COLORS = [
    (255,  80,  80),
    ( 80, 255,  80),
    ( 80,  80, 255),
    (255, 255,  80),
    (255,  80, 255),
]

CLASS_HEX = ["#ef4444", "#22c55e", "#3b82f6", "#eab308", "#a855f7"]

CLF_PATH = "/app/lemon_classifier.onnx"
SEG_PATH = "/app/lemon_seg.onnx"


# ─── Model loading ────────────────────────────────────────────────────────────
def _make_session(path: str, threads: int = None):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


print("Loading models...")
clf_session = _make_session(CLF_PATH)
seg_session = _make_session(SEG_PATH, threads=os.cpu_count())
print("Models loaded.")


# ─── Preprocessing ────────────────────────────────────────────────────────────
def load_img_rgb(pil_img: PILImage.Image) -> np.ndarray:
    if pil_img.mode == "RGBA":
        bg = PILImage.new("RGBA", pil_img.size, (114, 114, 114, 255))
        bg.paste(pil_img, mask=pil_img.split()[3])
        return np.array(bg.convert("RGB"))
    return np.array(pil_img.convert("RGB"))


def preprocess_clf(img_rgb: np.ndarray) -> np.ndarray:
    img = PILImage.fromarray(img_rgb).resize(CLF_IMG_SIZE)
    return np.expand_dims(np.array(img, dtype=np.float32), 0)


def preprocess_seg(img_rgb: np.ndarray, img_size: int = SEG_IMG_SIZE):
    orig_h, orig_w = img_rgb.shape[:2]
    scale          = img_size / max(orig_h, orig_w)
    new_h, new_w   = int(round(orig_h * scale)), int(round(orig_w * scale))
    resized        = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_h, pad_w   = img_size - new_h, img_size - new_w
    top, left      = pad_h // 2, pad_w // 2
    padded = cv2.copyMakeBorder(
        resized, top, pad_h - top, left, pad_w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    tensor = np.transpose(padded.astype(np.float32) / 255.0, (2, 0, 1))[np.newaxis]
    return tensor, (scale, top, left, orig_h, orig_w)


# ─── Postprocessing ───────────────────────────────────────────────────────────
def postprocess_seg(out0, out1, pad_info, img_size=SEG_IMG_SIZE):
    scale, pad_top, pad_left, orig_h, orig_w = pad_info
    preds      = out0[0].T
    boxes      = preds[:, :4]
    cls_scores = preds[:, 4:4 + NUM_CLASSES]
    mask_coefs = preds[:, 4 + NUM_CLASSES:]
    scores     = cls_scores.max(axis=1)
    class_ids  = cls_scores.argmax(axis=1)

    keep = scores > CONF_THRESH
    boxes, scores, class_ids, mask_coefs = (
        boxes[keep], scores[keep], class_ids[keep], mask_coefs[keep],
    )
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), scores.tolist(), CONF_THRESH, IOU_THRESH)
    if len(indices) == 0:
        return []

    protos     = out1[0]
    detections = []
    for idx in indices.flatten():
        mask_map  = (mask_coefs[idx] @ protos.reshape(32, -1)).reshape(*protos.shape[1:])
        mask_map  = 1 / (1 + np.exp(-mask_map))
        mask_full = cv2.resize(mask_map, (img_size, img_size))
        mask_crop = mask_full[
            pad_top : pad_top + int(orig_h * scale),
            pad_left : pad_left + int(orig_w * scale),
        ]
        mask_orig = cv2.resize(mask_crop, (orig_w, orig_h))

        box = boxes_xyxy[idx].copy()
        box[[0, 2]] = (box[[0, 2]] - pad_left) / scale
        box[[1, 3]] = (box[[1, 3]] - pad_top) / scale
        box = np.clip(box, [0, 0, 0, 0], [orig_w, orig_h, orig_w, orig_h]).astype(int)

        x1b, y1b, x2b, y2b = box
        mask_bin     = (mask_orig > 0.5).astype(np.uint8)
        mask_clipped = np.zeros_like(mask_bin)
        mask_clipped[y1b:y2b, x1b:x2b] = mask_bin[y1b:y2b, x1b:x2b]

        detections.append({
            "bbox"      : box.tolist(),
            "score"     : float(scores[idx]),
            "class_id"  : int(class_ids[idx]),
            "class_name": CLASS_NAMES[int(class_ids[idx])],
            "mask"      : mask_clipped,
        })
    return detections


# ─── Pipeline ─────────────────────────────────────────────────────────────────
def run_pipeline(img_rgb: np.ndarray):
    t_start    = time.time()
    clf_input  = clf_session.get_inputs()[0].name
    clf_output = clf_session.get_outputs()[0].name
    seg_input  = seg_session.get_inputs()[0].name
    seg_out0   = seg_session.get_outputs()[0].name
    seg_out1   = seg_session.get_outputs()[1].name

    t0    = time.time()
    prob  = clf_session.run([clf_output], {clf_input: preprocess_clf(img_rgb)})[0][0][0]
    label = "unhealthy" if prob >= HEALTHY_THRESH else "healthy"
    conf  = prob if label == "unhealthy" else 1 - prob
    t_clf = (time.time() - t0) * 1000

    if label == "unhealthy":
        t0 = time.time()
        tensor, pad_info = preprocess_seg(img_rgb)
        out0, out1 = seg_session.run([seg_out0, seg_out1], {seg_input: tensor})
        dets  = postprocess_seg(out0, out1, pad_info)
        t_seg = (time.time() - t0) * 1000
    else:
        dets, t_seg = [], 0.0

    return {
        "orig_img"      : img_rgb,
        "classification": {"label": label, "confidence": float(conf)},
        "detections"    : dets,
        "timings_ms"    : {
            "classifier": t_clf,
            "segmentor" : t_seg,
            "total"     : (time.time() - t_start) * 1000,
        },
    }


# ─── Visualization ────────────────────────────────────────────────────────────
def visualize(result: dict) -> np.ndarray:
    img = result["orig_img"].copy()

    for det in result["detections"]:
        color           = COLORS[det["class_id"] % len(COLORS)]
        x1, y1, x2, y2 = det["bbox"]
        font, fs, th, p = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1, 3

        overlay = img.copy()
        overlay[det["mask"] == 1] = color
        img = cv2.addWeighted(img, 0.5, overlay, 0.5, 0)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        lbl         = f"{det['class_name']} {det['score']:.2f}"
        (tw, fh), _ = cv2.getTextSize(lbl, font, fs, th)
        ty0         = max(y1 - fh - p * 2, 0)
        ty1         = ty0 + fh + p * 2
        cv2.rectangle(img, (x1, ty0), (x1 + tw + p * 2, ty1), color, -1)
        cv2.putText(img, lbl, (x1 + p, ty1 - p), font, fs, (255, 255, 255), th, cv2.LINE_AA)

    clf   = result["classification"]
    color = (255, 60, 60) if clf["label"] == "unhealthy" else (60, 220, 60)
    text  = f"{clf['label'].upper()}  {clf['confidence']:.0%}"
    (tw, fh), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    ov = img.copy()
    cv2.rectangle(ov, (5, 5), (tw + 15, fh + 20), (0, 0, 0), -1)
    img = cv2.addWeighted(img, 0.4, ov, 0.6, 0)
    cv2.putText(img, text, (10, fh + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return img


# ─── Gradio handler ───────────────────────────────────────────────────────────
def predict(images):
    if not images:
        raise gr.Error("No images provided.")

    gallery_imgs = []
    table_rows   = []
    n_healthy = n_unhealthy = n_dets = 0
    total_ms = 0.0

    for item in images:
        pil_img = item[0] if isinstance(item, tuple) else item
        img_rgb = load_img_rgb(pil_img)
        result  = run_pipeline(img_rgb)
        vis     = visualize(result)

        clf   = result["classification"]
        dets  = result["detections"]
        label = clf["label"]
        t     = result["timings_ms"]

        n_healthy   += label == "healthy"
        n_unhealthy += label == "unhealthy"
        n_dets      += len(dets)
        total_ms    += t["total"]

        gallery_imgs.append(PILImage.fromarray(vis))
        det_str = ", ".join(f"{d['class_name']} ({d['score']:.2f})" for d in dets) or "—"
        table_rows.append([
            label.upper(),
            f"{clf['confidence']:.1%}",
            str(len(dets)),
            det_str,
            f"{t['total']:.0f} ms",
        ])

    avg_ms = total_ms / len(images)
    stats = f"""
    <div style="display:flex;gap:10px;flex-wrap:wrap;margin:12px 0">
        <div style="flex:1;min-width:90px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:12px 16px">
            <div style="font-size:0.68rem;font-weight:600;text-transform:uppercase;letter-spacing:0.1em;color:#94a3b8;margin-bottom:4px">Images</div>
            <div style="font-size:1.4rem;font-weight:700;color:#0f172a;font-family:monospace">{len(images)}</div>
        </div>
        <div style="flex:1;min-width:90px;background:#f0fdf4;border:1px solid #bbf7d0;border-radius:10px;padding:12px 16px">
            <div style="font-size:0.68rem;font-weight:600;text-transform:uppercase;letter-spacing:0.1em;color:#94a3b8;margin-bottom:4px">Healthy</div>
            <div style="font-size:1.4rem;font-weight:700;color:#16a34a;font-family:monospace">{n_healthy}</div>
        </div>
        <div style="flex:1;min-width:90px;background:#fef2f2;border:1px solid #fecaca;border-radius:10px;padding:12px 16px">
            <div style="font-size:0.68rem;font-weight:600;text-transform:uppercase;letter-spacing:0.1em;color:#94a3b8;margin-bottom:4px">Unhealthy</div>
            <div style="font-size:1.4rem;font-weight:700;color:#dc2626;font-family:monospace">{n_unhealthy}</div>
        </div>
        <div style="flex:1;min-width:90px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:12px 16px">
            <div style="font-size:0.68rem;font-weight:600;text-transform:uppercase;letter-spacing:0.1em;color:#94a3b8;margin-bottom:4px">Defects</div>
            <div style="font-size:1.4rem;font-weight:700;color:#0f172a;font-family:monospace">{n_dets}</div>
        </div>
        <div style="flex:1;min-width:90px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:12px 16px">
            <div style="font-size:0.68rem;font-weight:600;text-transform:uppercase;letter-spacing:0.1em;color:#94a3b8;margin-bottom:4px">Avg latency</div>
            <div style="font-size:1.4rem;font-weight:700;color:#0f172a;font-family:monospace">{avg_ms:.0f} ms</div>
        </div>
    </div>
    """
    return gallery_imgs, table_rows, stats


# ─── CSS ──────────────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=DM+Mono:wght@400;500&display=swap');
body, .gradio-container { font-family: 'DM Sans', sans-serif !important; }
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
#run-btn { background: #0f172a !important; border-radius: 8px !important; }
"""


# ─── UI ───────────────────────────────────────────────────────────────────────
with gr.Blocks(css=CSS, title="Lemon Defect Detection") as demo:

    gr.HTML("""
    <div style="padding:1.5rem 0 1rem;border-bottom:1px solid #e2e8f0;margin-bottom:1.2rem">
        <div style="font-size:1.45rem;font-weight:600;color:#0f172a;letter-spacing:-0.02em;margin-bottom:3px">
            Lemon Defect Detection
        </div>
        <div style="font-size:0.8rem;color:#64748b">
            Two-stage pipeline — binary classifier + YOLOv8 instance segmentation
        </div>
    </div>
    """)

    with gr.Tabs():

        with gr.Tab("Run inference"):
            img_input = gr.Gallery(
                label="Upload lemon images",
                type="pil",
                columns=4,
                height=260,
                interactive=True,
            )
            run_btn = gr.Button("Run pipeline", variant="primary", elem_id="run-btn")

            stats_out   = gr.HTML()
            gallery_out = gr.Gallery(
                label="Results",
                columns=3,
                height=500,
                interactive=False,
                object_fit="contain",
            )
            table_out = gr.Dataframe(
                headers=["Status", "Confidence", "Detections", "Defects", "Latency"],
                datatype=["str", "str", "str", "str", "str"],
                label="Per-image breakdown",
                interactive=False,
                wrap=True,
            )
            run_btn.click(
                fn=predict,
                inputs=img_input,
                outputs=[gallery_out, table_out, stats_out],
            )

        with gr.Tab("About"):
            gr.Markdown("""
### Pipeline

| Stage | Model | Input size | Output |
|---|---|---|---|
| 1 — Classifier | Binary CNN | 224 × 224 | healthy / unhealthy + confidence |
| 2 — Segmentor | YOLOv8-seg | 640 × 640 | Bounding boxes + instance masks |

Segmentation runs **only** on unhealthy lemons.

### Defect classes
`blemish` · `dark_style_remains` · `gangrene` · `illness` · `mould`

### Thresholds
| Parameter | Value |
|---|---|
| Confidence | 0.25 |
| IoU (NMS) | 0.45 |
| Healthy boundary | 0.50 |
""")

demo.launch(server_name="0.0.0.0", server_port=7860)