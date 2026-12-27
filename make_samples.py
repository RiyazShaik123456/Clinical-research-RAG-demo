"""Create fictional sample documents. No real drug, trial or patient."""
from pathlib import Path
from docx import Document

SAMPLES = {
    "trial_report.docx": "Fictional trial DEMO-001 studied the invented drug Examplamab in 120 adults. "
                         "The most common side effect was headache.",
    "regulatory.docx": "Fictional guidance: serious adverse events must be reported to the sponsor within 24 hours.",
}
Path("samples").mkdir(exist_ok=True)
for name, text in SAMPLES.items():
    doc = Document()
    doc.add_paragraph(text)
    doc.save(f"samples/{name}")
