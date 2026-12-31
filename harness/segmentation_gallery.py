"""Offline gallery with only relative links to the local SAM3 review files."""
from html import escape
import json
from urllib.parse import quote


def gallery(root, manifests):
    cards = []
    for path in manifests:
        data = json.loads(path.read_text(encoding="utf-8"))
        base = quote(path.parent.relative_to(root).as_posix())

        def picture(name, label):
            return (f'<a href="{base}/{name}"><img loading="lazy" alt="{label}" '
                    f'src="{base}/{name}">{label}</a>')

        images = [picture("original.png", "Original")]
        roi = data.get("roi_xyxy")
        if roi:
            images.append(picture("crop.png", "Search crop"))
        if data["segment_method"] == "contrast":
            images.append(picture("contrast.png", "Enhanced contrast"))
        box = data.get("box_xyxy")
        if data["objects"] or roi or box:
            images.append(picture("overlay.png", "Mask overlay"))
        selection = data.get("selection", {})
        chosen = selection.get("selected_index")
        parts = []
        for obj in data["objects"]:
            i = obj["index"]
            label = f"#{i} · {obj['score']:.3f}"
            if chosen == i:
                label += " · Selected"
            parts.append(picture(f"cutout_{i:03d}.png", label)
                         + f'<a href="{base}/mask_{i:03d}.png">Mask #{i}</a>')
        status = ("1 candidate" if len(parts) == 1 else f"{len(parts)} candidates") if parts else "No detections"
        if data["cached"]:
            status += " · Cached"
        summary = "" if not selection else (
            f' · {"None selected" if chosen is None else "Candidate #" + str(chosen)} · {selection["reason"]}')
        role = {"reference": "Reference", "target": "Target", "diagnostic": "Offline comparison",
                "region_preview": "Region preview · Identity unconfirmed",
                "proposal": "Crop proposal only · Unconfirmed"}.get(data.get("purpose"), "Target")
        info = (f'Round {data["round"]} · {data["path"]} · {data["camera"]} · '
                f'Threshold {data["threshold"]} · {status}{summary} · {roi or "Full frame"}')
        if box:
            info += f" · Positive box prompt {box}"
        details = ("<details><summary>Selection criteria</summary><pre>" +
                   escape(json.dumps(selection, indent=2, ensure_ascii=False)) + "</pre></details>" if selection else "")
        cards.append(f'<article><h2>{role} · {escape(data.get("prompt", data["target"]))}</h2>{escape(info)} '
                     f'<a href="{base}/metadata.json">Details</a><small>{escape(str(data["frame_id"]))}</small>'
                     f'<div>{"".join(images)}</div><div class="parts">{"".join(parts)}</div>{details}</article>')
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SAM3 segmentation review</title><style>
body{max-width:1100px;margin:auto;padding:18px;background:#f2f5f7;color:#163345;font:16px/1.6 system-ui;overflow-wrap:anywhere}
article{background:white;padding:20px;border-radius:12px;margin:18px 0}h2{margin:0 0 6px;font-size:20px}
pre{white-space:pre-wrap}small{display:block;color:#496477}div{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
a{color:#00685d}div a{max-width:min(340px,100%);text-align:center}img{display:block;margin:12px auto 0;max-width:100%;height:auto}
.parts img{max-height:130px;background:#e5e9ef}</style>
<h1>SAM3 segmentation review</h1>Select an image to view it at full size. Candidate IDs follow the model output order. Scores alone do not confirm object identity.
""" + "".join(cards) + "</html>"
