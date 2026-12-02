from pathlib import Path

class PDFScanner:

    def __init__(self, raw_dir="data/raw"):
        self.raw_dir = Path(raw_dir)

    def scan(self):

        if not self.raw_dir.exists():
            raise FileNotFoundError(
                f"Directory not found: {self.raw_dir}"
            )

        pdf_files = sorted(
            path for path in self.raw_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() == ".pdf"
        )

        return pdf_files