"""Create new artifacts only in the configured output directory."""
import csv
import io
import json
import math
import re
from pathlib import Path
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import simpleSplit
from config import OUTPUTS_DIR

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
NAME_SCHEMA = {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$"}


def save_bytes(directory: Path, name: str, suffix: str, data: bytes):
    if not NAME.fullmatch(name) or name.upper() in RESERVED:
        raise ValueError("Use a safe artifact name of 1-80 letters, digits, '_' or '-'.")
    directory.mkdir(parents=True, exist_ok=True)
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("Artifact exceeds the 20 MiB limit.")
    path = directory.resolve() / (name + suffix)
    # Exclusive create rejects existing files and symlinks instead of overwriting.
    with path.open("xb") as stream:
        try:
            stream.write(data)
        except BaseException:
            stream.close()
            path.unlink(missing_ok=True)
            raise
    return {"filename": path.name, "bytes": len(data)}


def csv_bytes(rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        raise ValueError("CSV must include at least one column.")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    # Avoid formula injection when opening generated files in spreadsheet software.
    def cell(value):
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
        if isinstance(text, str) and text.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + text
        if isinstance(text, str) and text.startswith(("\t", "\r", "\n")):
            return "'" + text
        return text
    writer.writerow({field: cell(field) for field in fields})
    writer.writerows({key: cell(value) for key, value in row.items()} for row in rows)
    return stream.getvalue().encode("utf-8-sig")


def pdf_bytes(text):
    stream = io.BytesIO()
    document = canvas.Canvas(stream, pagesize=letter)
    width, height = letter
    margin, y = 50, height - 50
    for paragraph in text.splitlines():
        # Wrap even long unbroken tokens rather than silently cutting them.
        lines = simpleSplit(paragraph, "Helvetica", 10, width - 2 * margin) or [""]
        for line in lines:
            while line or line == "":
                cut = len(line)
                while cut > 1 and document.stringWidth(line[:cut], "Helvetica", 10) > width - 2 * margin:
                    cut = max(1, cut // 2)
                if y < margin:
                    document.showPage()
                    y = height - margin
                document.setFont("Helvetica", 10)
                document.drawString(margin, y, line[:cut])
                y -= 14
                if cut == len(line):
                    break
                line = line[cut:]
    document.save()
    return stream.getvalue()


def chart_bytes(series):
    if not all(math.isfinite(v) for v in series):
        raise ValueError("Chart values must be finite.")
    w, h, pad = 800, 400, 40
    image = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(pad, pad), (pad, h-pad), (w-pad, h-pad)], fill="black", width=2)
    scale = max(abs(v) for v in series) or 1
    scaled = [v / scale for v in series]
    low, high = min(scaled), max(scaled)
    points = [(pad + int(i * (w-2*pad) / max(1, len(series)-1)),
               h-pad-int((v-low) * (h-2*pad) / ((high-low) or 1))) for i,v in enumerate(scaled)]
    if len(points) > 1:
        draw.line(points, fill="#2563eb", width=3)
    else:
        x, y = points[0]
        draw.ellipse((x-3, y-3, x+3, y+3), fill="#2563eb")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def register_output_tools(runtime, directory: Path = OUTPUTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    directory = directory.resolve()

    def register(name, desc, key, schema, suffix, encode):
        @runtime.register(name, desc, {"type": "object", "additionalProperties": False,
                          "properties": {"name": NAME_SCHEMA, key: schema}, "required": ["name", key]})
        def create(args):
            return save_bytes(directory, args["name"], suffix, encode(args[key]))

    register("save_json", "Create a new JSON artifact (no overwrites).", "data", {}, ".json",
             lambda data: json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    register("save_csv", "Create a new CSV artifact (no overwrites).", "rows",
             {"type": "array", "minItems": 1, "maxItems": 10000, "items": {"type": "object"}}, ".csv", csv_bytes)
    register("save_pdf", "Create a new plaintext PDF (no overwrites).", "text",
             {"type": "string", "minLength": 1, "maxLength": 60000}, ".pdf", pdf_bytes)
    register("save_chart", "Create a new PNG line chart (no overwrites).", "series",
             {"type": "array", "minItems": 1, "maxItems": 10000, "items": {"type": "number"}}, ".png", chart_bytes)
