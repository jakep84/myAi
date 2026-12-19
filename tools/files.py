"""Bounded, read-only ingestion from an explicitly chosen workspace."""
import csv
from pathlib import Path
from pypdf import PdfReader
from PIL import Image
from config import WORKSPACE_DIR

MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_TEXT = 16000
MAX_PDF_PAGES = 50
TEXT_EXTENSIONS = {".txt", ".md", ".log", ".json", ".py", ".csv"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def workspace_file(root: Path, name: str) -> Path:
    root = root.resolve()
    path = Path(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Use a workspace-relative filename without parent traversal.")
    if any(part.startswith(".") or ":" in part or "\\" in part for part in path.parts):
        raise ValueError("Hidden paths and drive-qualified filenames are not supported; use '/' separators.")
    if any(part.lower() in {"secrets", "credentials", "__pycache__"} for part in path.parts):
        raise ValueError("Sensitive or internal directories are not supported.")
    cursor = root
    for part in path.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("Symbolic links are not supported.")
    resolved = cursor.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("File is missing or outside the workspace.")
    if resolved.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File exceeds the 20 MiB ingestion limit.")
    return resolved


def read_pdf(path: Path):
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")
    pages = []
    length = 0
    for page in reader.pages[:MAX_PDF_PAGES]:
        content = (page.extract_text() or "")[:MAX_TEXT - length]
        pages.append(content)
        length += len(content)
        if length >= MAX_TEXT:
            break
    return {"type": "pdf", "text": "\n".join(pages)[:MAX_TEXT],
            "page_count": len(reader.pages), "truncated": len(pages) < len(reader.pages) or length >= MAX_TEXT}


def read_csv(path: Path, max_rows: int):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = []
        for i, row in enumerate(reader):
            if i >= max_rows:
                return {"type": "csv", "columns": reader.fieldnames, "preview": rows, "truncated": True}
            rows.append(row)
        return {"type": "csv", "columns": reader.fieldnames, "preview": rows, "truncated": False}


def ingest(path: Path, max_rows: int):
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".csv":
        return read_csv(path, max_rows)
    if ext in IMAGE_EXTENSIONS:
        with Image.open(path) as im:
            return {"type": "image", "format": im.format, "mode": im.mode, "size": im.size}
    if ext in TEXT_EXTENSIONS:
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            content = stream.read(MAX_TEXT + 1)
        return {"type": "text", "text": content[:MAX_TEXT], "truncated": len(content) > MAX_TEXT}
    raise ValueError("Unsupported file type.")


def register_file_tools(runtime, workspace: Path = WORKSPACE_DIR):
    workspace.mkdir(parents=True, exist_ok=True)
    workspace = workspace.resolve()

    @runtime.register("ingest_files", "Read workspace-relative PDF, CSV, text, or image metadata. Use '/' separators.",
                      {"type": "object", "additionalProperties": False, "properties": {
                          "paths": {"type": "array", "minItems": 1, "maxItems": 8,
                                    "items": {"type": "string", "minLength": 1, "maxLength": 300}},
                          "max_rows": {"type": "integer", "minimum": 1, "maximum": 100}
                      }, "required": ["paths"]})
    def ingest_files(args):
        results = []
        for name in args["paths"]:
            try:
                results.append({"path": name, **ingest(workspace_file(workspace, name), args.get("max_rows", 20))})
            except ValueError as exc:
                results.append({"path": name, "error": str(exc)})
            except Exception as exc:
                results.append({"path": name, "error": f"Could not read file ({type(exc).__name__})."})
        return {"ingested": results}
