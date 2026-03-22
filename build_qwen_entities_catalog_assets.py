import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_JSON = ROOT / "qwen_entities_dataset.json"
OUTPUT_JS = ROOT / "qwen_entities_catalog_data.js"

TYPE_LABELS = {
    "place": "Места",
    "route": "Маршруты",
    "tour": "Туры",
    "excursion": "Экскурсии",
}


def build_yandex_url(coord: dict | None) -> str:
    if not coord or coord.get("lat") is None or coord.get("lon") is None:
        return ""
    lat = coord["lat"]
    lon = coord["lon"]
    return f"https://yandex.ru/maps/?ll={lon}%2C{lat}&z=14&pt={lon},{lat},pm2rdm"


def clean_title(title: str) -> str:
    title = re.sub(r"\s+", " ", (title or "").strip())
    if not title:
        return ""
    return title[0].upper() + title[1:]


def split_clean_tags(tags: list[str]) -> list[str]:
    cleaned = []
    for tag in tags or []:
        for part in str(tag).split(","):
            value = re.sub(r"\s+", " ", part).strip(" .:-")
            if not value:
                continue
            if len(value) < 2 or len(value) > 40:
                continue
            if "лакокакое" in value.lower():
                continue
            if value not in cleaned:
                cleaned.append(value)
    return cleaned[:8]


def normalize_entity(item: dict) -> dict:
    title = clean_title(item.get("title", ""))
    entity_type = item.get("entity_type", "")
    page_sections = split_clean_tags(item.get("page_sections", []))
    tags = split_clean_tags(item.get("tags", []))
    for section in page_sections:
        if section not in tags:
            tags.append(section)
    if entity_type and entity_type not in tags:
        tags.append(entity_type)
    return {
        "title": title,
        "type": entity_type,
        "typeLabel": TYPE_LABELS.get(entity_type, entity_type),
        "description": item.get("description", ""),
        "summary": item.get("description", ""),
        "imageUrl": item.get("image_url", ""),
        "sourceUrl": item.get("source_url", ""),
        "sourceTitle": item.get("source_page_title", title),
        "confidence": item.get("confidence", "medium"),
        "tags": tags,
        "sections": page_sections,
        "yandexUrl": "",
    }


def main() -> None:
    payload = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    items = [normalize_entity(item) for item in payload.get("entities", []) if item.get("title") and item.get("description")]
    all_tags = []
    for item in items:
        for tag in item.get("tags", []):
            if tag not in all_tags:
                all_tags.append(tag)
    data = {
        "title": "Qwen Entity Catalog",
        "count": len(items),
        "types": [{"key": key, "label": TYPE_LABELS[key]} for key in ("place", "route", "tour", "excursion")],
        "tags": all_tags,
        "items": items,
    }
    OUTPUT_JS.write_text("window.QWEN_ENTITY_CATALOG_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"Собрано сущностей: {len(items)}")
    print(f"Файл: {OUTPUT_JS.name}")


if __name__ == "__main__":
    main()
