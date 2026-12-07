"""Read-only extraction of supplied reviewer evidence for a local audit."""
from pathlib import Path
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def inspect_docx(path, dest):
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
        rels = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
        rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        records = []
        for i, child in enumerate(root.find("w:body", NS)):
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                text = "".join(t.text or "" for t in child.findall(".//w:t", NS))
                images = [rel_map.get(b.attrib.get("{" + NS["r"] + "}embed"), "") for b in child.findall(".//a:blip", NS)]
                records.append({"body_index": i, "kind": tag, "text": text, "images": images})
            elif tag == "tbl":
                rows = [["\n".join("".join(t.text or "" for t in p.findall(".//w:t", NS))
                                   for p in cell.findall("w:p", NS)) for cell in row.findall("w:tc", NS)]
                        for row in child.findall("w:tr", NS)]
                records.append({"body_index": i, "kind": tag, "rows": rows})
        image_folder = dest / path.stem / "media"
        image_folder.mkdir(parents=True, exist_ok=True)
        image_hashes = {}
        for name in archive.namelist():
            if name.startswith("word/media/"):
                content = archive.read(name)
                (image_folder / Path(name).name).write_bytes(content)
                image_hashes[name] = hashlib.sha256(content).hexdigest()
    result = {"source_name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "records": records, "image_hashes": image_hashes}
    (dest / (path.stem + ".json")).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    text = []
    for record in records:
        if record["kind"] == "p":
            text.append(f"P{record['body_index']}: {record['text']}")
            if record["images"]:
                text.append("IMAGES: " + ", ".join(record["images"]))
        else:
            text.append(f"TABLE AT BODY {record['body_index']}")
            text.extend(" || ".join(row) for row in record["rows"])
    (dest / (path.stem + ".txt")).write_text("\n".join(text), encoding="utf-8")
    print(f"{path.name}: {sum(r['kind']=='tbl' for r in records)} tables, {len(image_hashes)} media assets")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1] / ".audit_work/sources")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.source.glob("JADS_1703*.docx")):
        inspect_docx(path, args.dest)
    from pypdf import PdfReader
    pdf = next(args.source.glob("*.pdf"))
    pages = [page.extract_text() or "" for page in PdfReader(pdf).pages]
    (args.dest / "reviewer_decision.txt").write_text("\n\n".join(f"PAGE {i+1}\n{t}" for i, t in enumerate(pages)), encoding="utf-8")
    print(f"Reviewer decision: {len(pages)} pages")


if __name__ == "__main__":
    main()
