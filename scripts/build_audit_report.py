"""Build a readable audit report and a local reproducibility archive."""
from pathlib import Path
import argparse
import csv
import hashlib
from html import escape
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build(output, archive=False):
    audit=json.loads((output/"audit/comprehensive_audit.json").read_text(encoding="utf-8"))
    numeric=json.loads((output/"json/revision_claim_audit.json").read_text(encoding="utf-8"))
    visual_path=output/"audit/visual_review.json"
    visual=json.loads(visual_path.read_text(encoding="utf-8")) if visual_path.exists() else {}
    reviewed=visual.get("reviewed_files",{})
    current_visual=bool(reviewed) and all(
        (output/relative).is_file() and hashlib.sha256((output/relative).read_bytes()).hexdigest()==digest
        for relative,digest in reviewed.items()
    )
    visual_status=visual.get("status","belum dicatat") if current_visual else "perlu inspeksi visual versi hasil saat ini"
    coverage=list(csv.DictReader((output/"tables/reviewer_comment_coverage.csv").open(encoding="utf-8")))
    rows="".join("<tr>"+"".join("<td>"+escape(row.get(key,""))+"</td>" for key in ["concern","request","status","reviewer_pdf_pages","limitation_or_document_action"])+"</tr>" for row in coverage)
    limits=(output/"submission/chemical_information_limits.txt").read_text(encoding="utf-8")
    fixes=[
        "Tabel 3: macro precision Decision Tree dibetulkan menjadi 0.9134 ± 0.0592; tanda ± yang hilang diperbaiki.",
        "Tabel 1–8 disinkronkan langsung dari hasil komputasi; nested table pada Tabel 5 diganti isi sel Word yang sederhana.",
        "Tabel 6 kini melaporkan recall Phase 3 pada CV yang sebelumnya diberi tanda kosong; nilainya berasal dari fold training yang sama.",
        "Figure 1 menunjukkan split sebelum pengembangan model dan preprocessing hanya di training fold.",
        "Figure 2 memakai error bar sample SD; SD tidak lagi ditampilkan sebagai seri batang terpisah.",
        "Figure 3 memuat seluruh confusion counts dan support; Figure 4 menyatukan enam metode dalam panel berlabel konsisten.",
        "Figure 5 memakai level HLB diskret, observasi OOF, jumlah sampel, serta mean dan sample SD; bukan confidence interval atau kurva kausal.",
        "Subbagian metode dinomori 3.1–3.7 agar lokasi yang disebut di surat respons sesuai dengan manuskrip.",
        "Uraian software/interpolator tambahan diganti agar sesuai dengan lingkungan terpatok dan implementasi yang benar-benar dijalankan.",
        "Baris accuracy dari classification_report tidak lagi disajikan sebagai kelas dengan support pecahan; accuracy dilaporkan di ringkasan agregat.",
        "Grafik holdout alternatif diberi label deskriptif post hoc, dan layout grafik dengan tabel diperbaiki agar label tidak bertumpuk.",
        "Dokumen asli dipertahankan. Salinan penyerahan yang sudah diselaraskan berada di outputs/submission.",
    ]
    body=f"""<!doctype html><html lang="id"><meta charset="utf-8"><title>Audit revisi JADS #1703</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#1a2733}}h1,h2{{line-height:1.2}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border:1px solid #cbd2d8;padding:9px;vertical-align:top;text-align:left}}th{{background:#eef2f4}}pre{{white-space:pre-wrap;font:14px/1.6 system-ui}}a{{color:#175ea8}}li{{margin-bottom:8px}}.status{{font-size:20px;font-weight:600}}</style>
<h1>Audit revisi JADS #1703</h1><p class="status">{audit['passed']}/{audit['checks']} pemeriksaan silang lulus; {audit['failed']} gagal.</p>
<p>{numeric['matching_claims']}/{numeric['checked_numeric_claims']} angka acuan manuskrip cocok pada presisi empat desimal. {audit['tables_read']} tabel CSV dan {audit['figures_decoded']} gambar dibaca; tiga dokumen penyerahan disinkronkan. Pemeriksaan visual versi akhir: {escape(visual_status)}.</p>
<h2>Run ulang dan konsistensi hasil</h2><p>Alur lengkap dijalankan ulang, termasuk lima-fold training CV, bootstrap 5.000 resample, sensitivitas 50 seed, SHAP dan 50 fold proxy-group. Hasil ilmiah dibandingkan dengan eksekusi dari folder output kosong; waktu proses tidak dituntut sama. Metrik ditelusuri kembali dari prediksi, confusion counts atau fold yang tersimpan.</p>
<h2>Tabel dan gambar</h2><ul>{''.join('<li>'+escape(item)+'</li>' for item in fixes)}</ul>
<h2>Dokumen akhir</h2><ul>
<li><a href="../submission/JADS_1703_Revised_Manuscript_Clean.docx">Manuskrip clean (Word)</a> dan <a href="../submission/JADS_1703_Revised_Manuscript_Clean.pdf">PDF</a></li>
<li><a href="../submission/JADS_1703_Revised_Manuscript_Highlighted.docx">Manuskrip highlighted (Word)</a> dan <a href="../submission/JADS_1703_Revised_Manuscript_Highlighted.pdf">PDF</a></li>
<li><a href="../submission/JADS_1703_Response_to_Reviewers.docx">Response to reviewers (Word)</a> dan <a href="../submission/JADS_1703_Response_to_Reviewers.pdf">PDF</a></li></ul>
<h2>Cakupan komentar reviewer</h2><p>Setiap butir ditelusuri ke PDF reviewer, respons, manuskrip dan hasil. Status keterbatasan menunjukkan bahwa permintaan dijawab secara transparan; status itu tidak menyatakan eksperimen tambahan telah dilakukan.</p>
<table><thead><tr><th>Butir</th><th>Permintaan</th><th>Status bukti</th><th>Halaman PDF reviewer</th><th>Batas atau tindakan dokumen</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Batasan kimia dan eksperimen</h2><pre>{escape(limits)}</pre>
<h2>Arsip dan berkas acuan</h2><p>Workbook Excel acuan memiliki dua tab versi lama; Fig 2 dan Fig 4 digunakan untuk audit 60 nilai yang relevan. Tabel dan gambar penyerahan baru berada di outputs/manuscript. URL Zenodo yang diberikan dipertahankan sebagai referensi arsip penulis. Isi arsip eksternal belum berhasil diverifikasi; sesi ini tidak melakukan unggahan. Paket revisi lokal tidak diklaim sudah berada di arsip tersebut.</p>
<h2>Bukti audit</h2><ul><li><a href="comprehensive_checks.csv">Daftar pemeriksaan silang</a></li><li><a href="artifact_inventory.csv">Inventaris artefak</a></li><li><a href="visual_review.json">Catatan inspeksi visual</a></li><li><a href="../tables/reviewer_comment_coverage.csv">Matriks reviewer</a></li><li><a href="../json/artifact_manifest.json">Hash input, source dan hasil</a></li></ul>
</html>"""
    report=output/"audit/AUDIT_REPORT.html"
    report.write_text(body,encoding="utf-8")
    if archive:
        target=output/"JADS_1703_Reproducibility_Package.zip"
        with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as package:
            for folder in ["src","scripts","tests","reference","data"]:
                for path in sorted((ROOT/folder).rglob("*")):
                    if path.is_file() and "__pycache__" not in path.parts:
                        package.write(path,path.relative_to(ROOT))
            for filename in ["README.md","requirements.txt","run.bat","run.ps1","run.sh",".gitignore"]:
                package.write(ROOT/filename,filename)
            for folder in ["tables","figures","json","snippets","manuscript","submission","audit"]:
                for path in sorted((output/folder).rglob("*")):
                    if path.is_file() and path.name != "reproducibility_package.json":
                        package.write(path,Path("outputs")/path.relative_to(output))
            for filename in ["data_dictionary.csv","protocol_summary.txt","logs/run_completion_log.txt","logs/verification.json","logs/unit_tests.log","logs/final_comprehensive_run.log","logs/comprehensive_crosscheck.log"]:
                path=output/filename
                if path.exists(): package.write(path,Path("outputs")/filename)
        with zipfile.ZipFile(target) as package:
            invalid=package.testzip()
            if invalid: raise ValueError(f"Archive integrity failed: {invalid}")
            members=len(package.namelist())
        metadata={"file":target.name,"members":members,"size_bytes":target.stat().st_size,"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),"integrity":"passed"}
        (output/"audit/reproducibility_package.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        print(json.dumps(metadata,indent=2))
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--output",type=Path,default=ROOT/"outputs"); parser.add_argument("--archive",action="store_true")
    args=parser.parse_args(); build(args.output,args.archive)
