"""Fill page_template.html with page_data.json and write site/index.html."""
from pathlib import Path

root = Path(__file__).parent
html = (root / "page_template.html").read_text()
data = (root / "page_data.json").read_text()
(root / "site").mkdir(exist_ok=True)
(root / "site" / "index.html").write_text(html.replace("__DATA__", data))
print("wrote site/index.html")
