from typing import Dict, Any, List, Tuple
from pathlib import Path
import json
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from PIL import Image, ImageDraw
from config import OUTPUTS_DIR

def write_json_file(data: Any, name: str) -> str:
    out = OUTPUTS_DIR / f"{name}.json"
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(out)

def write_csv_file(rows: List[Dict[str, Any]], name: str) -> str:
    out = OUTPUTS_DIR / f"{name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return str(out)

def write_pdf_text(text: str, name: str) -> str:
    out = OUTPUTS_DIR / f"{name}.pdf"
    c = canvas.Canvas(str(out), pagesize=letter)
    width, height = letter
    margin, y = 50, letter[1] - 50
    for line in text.splitlines():
        if y < margin:
            c.showPage()
            y = letter[1] - margin
        c.drawString(margin, y, line[:110])
        y -= 14
    c.save()
    return str(out)

def _normalize(series: List[float], w: int, h: int, pad: int = 20) -> List[Tuple[int, int]]:
    if not series:
        return []
    mn, mx = min(series), max(series)
    rng = (mx - mn) or 1.0
    xs = [pad + int(i * (w - 2*pad) / max(1, len(series)-1)) for i in range(len(series))]
    ys = [h - pad - int((v - mn) * (h - 2*pad) / rng) for v in series]
    return list(zip(xs, ys))

def write_chart_png(series: List[float], name: str) -> str:
    w, h = 800, 400
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    # axes
    pad = 40
    draw.line([(pad, pad), (pad, h - pad), (w - pad, h - pad)], fill="black", width=2)

    pts = _normalize(series, w, h, pad=pad)
    if len(pts) >= 2:
        draw.line(pts, fill="black", width=2)

    out = OUTPUTS_DIR / f"{name}.png"
    img.save(out)
    return str(out)

def register_output_tools(runtime):
    @runtime.register(
        name="save_json",
        description="Save arbitrary JSON to data/outputs/<name>.json",
        schema={"type":"object","properties":{"name":{"type":"string"},"data":{}}, "required":["name","data"]}
    )
    def save_json(args: Dict[str, Any]):
        return {"path": write_json_file(args["data"], args["name"])}

    @runtime.register(
        name="save_csv",
        description="Save an array of objects to data/outputs/<name>.csv",
        schema={"type":"object","properties":{"name":{"type":"string"},"rows":{"type":"array","items":{}}}, "required":["name","rows"]}
    )
    def save_csv(args: Dict[str, Any]):
        return {"path": write_csv_file(args["rows"], args["name"])}

    @runtime.register(
        name="save_pdf",
        description="Write plaintext to a simple PDF at data/outputs/<name>.pdf",
        schema={"type":"object","properties":{"name":{"type":"string"},"text":{"type":"string"}}, "required":["name","text"]}
    )
    def save_pdf(args: Dict[str, Any]):
        return {"path": write_pdf_text(args["text"], args["name"])}

    @runtime.register(
        name="save_chart",
        description="Create a simple line chart PNG (no Matplotlib) at data/outputs/<name>.png",
        schema={"type":"object","properties":{"name":{"type":"string"},"series":{"type":"array","items":{"type":"number"}}}, "required":["name","series"]}
    )
    def save_chart(args: Dict[str, Any]):
        return {"path": write_chart_png(args["series"], args["name"])}
