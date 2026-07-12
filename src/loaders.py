import pdfplumber


def load_md(path):

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    return [
        {
            "text": text,
            "page": None,
            "source": path
        }
    ]


def load_pdf(path):

    docs = []

    with pdfplumber.open(path) as pdf:

        for i, page in enumerate(pdf.pages):

            text = page.extract_text()

            docs.append(
                {
                    "text": text,
                    "page": i + 1,
                    "source": path
                }
            )

    return docs