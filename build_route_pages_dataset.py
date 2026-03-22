import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_JSON = ROOT / "route_sections_data.json"
OUTPUT_JSON = ROOT / "route_pages_dataset.json"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/133.0.0.0 Safari/537.36"
)

SKIP_URL_PATTERNS = (
    "/category/",
    "/tag/",
    "/author/",
    "/search/",
    "/feed/",
    "/wp-json/",
    "/wp-admin/",
)

BLOCK_TAGS = {
    "address",
    "article",
    "aside",
    "blockquote",
    "caption",
    "div",
    "figcaption",
    "figure",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "li",
    "main",
    "ol",
    "p",
    "section",
    "table",
    "td",
    "th",
    "tr",
    "ul",
}

SKIP_TEXT_TAGS = {"script", "style", "noscript", "svg"}


def fetch_text(url: str) -> str:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "ru,en;q=0.9",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def fetch_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "ru,en;q=0.9",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def extract_wp_json_url(page_html: str) -> str:
    match = re.search(
        r'<link[^>]+rel="alternate"[^>]+type="application/json"[^>]+href="([^"]+/wp-json/wp/v2/(?:posts|pages)/\d+)"',
        page_html,
        flags=re.IGNORECASE,
    )
    if match:
        return unescape(match.group(1)).strip()
    return ""


def normalize_same_domain_link(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return ""
    if parsed.netloc not in ("yugohod.ru", "www.yugohod.ru"):
        return ""
    normalized = urllib.parse.urlunparse(
        ("https", "yugohod.ru", parsed.path.rstrip("/") + "/", "", "", "")
    )
    if any(pattern in normalized for pattern in SKIP_URL_PATTERNS):
        return ""
    return normalized


def dedupe_list(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


class ContentSequenceParser(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.skip_depth = 0
        self.blocks = []
        self.current_text = []
        self.image_index = 0

    def flush_text(self) -> None:
        if not self.current_text:
            return
        text = "".join(self.current_text).replace("\xa0", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        self.current_text.clear()
        if text:
            self.blocks.append(
                {
                    "type": "text",
                    "text": text,
                }
            )

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag in SKIP_TEXT_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if tag in BLOCK_TAGS:
            self.current_text.append("\n")
        if tag == "br":
            self.current_text.append("\n")
        if tag == "img":
            src = urllib.parse.urljoin(self.base_url, attrs_dict.get("src", "").strip())
            if not src:
                return
            self.flush_text()
            self.image_index += 1
            self.blocks.append(
                {
                    "type": "image",
                    "index": self.image_index,
                    "url": src,
                    "alt": attrs_dict.get("alt", "").strip(),
                    "title": attrs_dict.get("title", "").strip(),
                }
            )

    def handle_endtag(self, tag):
        if tag in SKIP_TEXT_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if tag in BLOCK_TAGS:
            self.current_text.append("\n")

    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        if data:
            self.current_text.append(data)

    def finish(self) -> list[dict]:
        self.flush_text()
        return self.blocks


def build_linear_content(blocks: list[dict]) -> str:
    parts = []
    for block in blocks:
        if block["type"] == "text":
            parts.append(block["text"])
        elif block["type"] == "image":
            parts.append(f'[IMAGE url="{block["url"]}" alt="{block.get("alt", "")}"]')
    return "\n\n".join(part for part in parts if part).strip()


def extract_links_from_blocks(blocks: list[dict]) -> list[str]:
    image_urls = [block["url"] for block in blocks if block["type"] == "image"]
    return dedupe_list(image_urls)


def collect_page_urls(payload: dict) -> list[str]:
    urls = []
    for section in payload.get("sections", []):
        normalized = normalize_same_domain_link(section.get("url", ""))
        if normalized:
            urls.append(normalized)

    for item in payload.get("all_items", []):
        for field in ("url", "source_url", "section_url"):
            normalized = normalize_same_domain_link(item.get(field, ""))
            if normalized:
                urls.append(normalized)

    return dedupe_list(urls)


def parse_page(url: str) -> dict:
    page_html = fetch_text(url)
    wp_json_url = extract_wp_json_url(page_html)
    if not wp_json_url:
        raise RuntimeError("No wp-json endpoint for page")

    payload = fetch_json(wp_json_url)
    title = re.sub(r"<[^>]+>", "", unescape((payload.get("title") or {}).get("rendered", ""))).strip()
    content_html = (payload.get("content") or {}).get("rendered", "")

    parser = ContentSequenceParser(url)
    parser.feed(content_html)
    blocks = parser.finish()
    linear_content = build_linear_content(blocks)
    image_urls = extract_links_from_blocks(blocks)

    return {
        "title": title,
        "url": url,
        "wp_json_url": wp_json_url,
        "published_time": payload.get("date", ""),
        "modified_time": payload.get("modified", ""),
        "blocks_count": len(blocks),
        "images_count": len(image_urls),
        "image_urls": image_urls,
        "content_blocks": blocks,
        "content_linear": linear_content,
    }


def main() -> None:
    payload = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    urls = collect_page_urls(payload)
    pages = []
    for index, url in enumerate(urls, start=1):
        print(f"[{index}/{len(urls)}] {url}")
        try:
            pages.append(parse_page(url))
        except Exception as error:
            pages.append(
                {
                    "title": "",
                    "url": url,
                    "error": str(error),
                    "content_blocks": [],
                    "content_linear": "",
                    "image_urls": [],
                    "images_count": 0,
                    "blocks_count": 0,
                }
            )

    result = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source": str(SOURCE_JSON),
        "pages_count": len(pages),
        "pages": pages,
    }
    OUTPUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
