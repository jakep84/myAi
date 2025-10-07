from typing import Dict, Any, List
from pathlib import Path
from pypdf import PdfReader
from PIL import Image
import pandas as pd
from io import BytesIO
from config import OUTPUTS_DIR

def read_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts)

def read_image_info(path: Path) -> Dict[str, Any]:
    im = Image.open(path)
    return {"format": im.format, "mode": im.mode, "size": im.size}

def read_csv_preview(path: Path, max_rows=20) -> Dict[str, Any]:
    df = pd.read_csv(path)
    head = df.head(max_rows)
    return {"rows": len(df), "columns": list(df.columns), "preview": head.to_dict(orient="records")}

def register_file_tools(runtime):
    @runtime.register(
        name="ingest_files",
        description="Ingest files and return summaries (PDF text extract, CSV preview, image info).",
        schema={
            "type":"object",
            "properties":{
                "paths":{"type":"array","items":{"type":"string"}},
                "max_rows":{"type":"integer","default":20}
            },
            "required":["paths"]
        }
    )
    def ingest_files(args: Dict[str, Any]):
        paths: List[str] = args.get("paths", [])
        max_rows = int(args.get("max_rows", 20))
        results = []
        for p in paths:
            pp = Path(p)
            if not pp.exists():
                results.append({"path": p, "error":"not found"})
                continue
            if pp.suffix.lower() in [".pdf"]:
                text = read_pdf_text(pp)
                results.append({"path": p, "type":"pdf", "text": text[:20000]})
            elif pp.suffix.lower() in [".csv"]:
                results.append({"path": p, "type":"csv", **read_csv_preview(pp, max_rows=max_rows)})
            elif pp.suffix.lower() in [".png",".jpg",".jpeg",".webp",".bmp",".tif",".tiff"]:
                results.append({"path": p, "type":"image", **read_image_info(pp)})
            else:
                results.append({"path": p, "type":"unknown"})
        return {"ingested": results}
