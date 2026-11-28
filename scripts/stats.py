"""统计站点文章数与字数，生成供首页引用的 Markdown 片段。"""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUTPUT = ROOT / "snippets" / "stats.md"

pages = sorted(DOCS.rglob("*.md"))
characters = 0
for page in pages:
    text = page.read_text(encoding="utf-8")
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)
    characters += len(re.sub(r"\s", "", text))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(
    f'<span class="quote-stats">本站目前共 <strong>{len(pages)}</strong> 页内容，'
    f"累计 <strong>{characters}</strong> 字。</span>\n",
    encoding="utf-8",
)
print(f"Stats: {len(pages)} pages, {characters} characters -> {OUTPUT}")
