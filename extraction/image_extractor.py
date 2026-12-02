import json
from pathlib import Path

import pymupdf

class ImageExtractor:

    def __init__(self, pdf_path, output_dir):
        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir)

        self.image_dir = self.output_dir / "images"
        self.image_dir.mkdir(parents=True, exist_ok=True)

    def extract(self):

        document = pymupdf.open(self.pdf_path)

        extracted_images = []
        saved_xrefs = set()

        for page_index, page in enumerate(document):

            page_number = page_index + 1

            images = page.get_images(full=True)

            for image_index, image_info in enumerate(images):

                xref = image_info[0]

                if xref == 0:
                    continue

                try:
                    image_data = document.extract_image(xref)

                    image_bytes = image_data["image"]
                    extension = image_data["ext"]

                    image_name = f"image_{xref}.{extension}"
                    image_path = self.image_dir / image_name

                    # Save each embedded image only once
                    if xref not in saved_xrefs:

                        with open(image_path, "wb") as file:
                            file.write(image_bytes)

                        saved_xrefs.add(xref)

                    # An image can appear multiple times
                    # or on multiple pages.
                    rectangles = page.get_image_rects(xref)

                    for occurrence_index, rect in enumerate(rectangles):

                        image_record = {
                            "content_type": "image",
                            "source": self.pdf_path.name,
                            "page": page_number,
                            "image_id": xref,
                            "image_index": image_index + 1,
                            "occurrence": occurrence_index + 1,
                            "file_name": image_name,
                            "file_path": str(image_path),
                            "format": extension,
                            "width": image_data["width"],
                            "height": image_data["height"],
                            "bbox": {
                                "x0": rect.x0,
                                "y0": rect.y0,
                                "x1": rect.x1,
                                "y1": rect.y1
                            }
                        }

                        extracted_images.append(image_record)

                except Exception as error:

                    print(
                        f"Could not extract image "
                        f"{xref} on page {page_number}: {error}"
                    )

        document.close()

        return extracted_images

    def process(self):

        images = self.extract()

        metadata_dir = self.output_dir / "metadata"
        metadata_dir.mkdir(parents=True, exist_ok=True)

        output_file = metadata_dir / "images.json"

        with open(output_file, "w", encoding="utf-8") as file:

            json.dump(
                images,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(f"Extracted {len(images)} image occurrences.")
        print(f"Image metadata saved to: {output_file}")

        return images