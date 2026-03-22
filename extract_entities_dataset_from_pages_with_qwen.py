import argparse
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PAGES_DATASET = ROOT / "route_pages_dataset.json"
ROUTES_DATASET = ROOT / "route_sections_data.json"
OUTPUT_DATASET = ROOT / "qwen_entities_dataset.json"

ENTITY_TYPES = {"place", "route", "tour", "excursion"}
COORDINATE_PAIR_RE = re.compile(r"(\d{2}\.\d{3,})\s*,\s*(\d{2}\.\d{3,})")
TITLE_REJECT_PREFIXES = (
    "координаты",
    "как добраться",
    "содержание",
    "информация",
    "обновлено",
    "важно",
    "маршрут начинается",
    "начнем",
    "начнём",
    "видно",
    "здесь",
    "далее",
    "отсюда",
    "можно",
)


def compact_text(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    pos = cut.rfind(" ")
    if pos > limit * 0.6:
        cut = cut[:pos]
    return cut + "..."


def normalize_title(value: str) -> str:
    return re.sub(r"[^a-zа-я0-9]+", " ", (value or "").lower()).strip()


def extract_first_json(text: str):
    decoder = json.JSONDecoder()
    for start_index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[start_index:])
            return obj
        except json.JSONDecodeError:
            continue
    raise ValueError("Model response does not contain valid JSON")


def run_llama(prompt: str, llama_cli: Path, model_path: Path, ctx_size: int, n_predict: int) -> str:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as handle:
        prompt_path = Path(handle.name)
        handle.write(prompt)

    try:
        command = [
            str(llama_cli),
            "-m",
            str(model_path),
            "-ngl",
            "auto",
            "-c",
            str(ctx_size),
            "-n",
            str(n_predict),
            "--simple-io",
            "--single-turn",
            "--no-display-prompt",
            "-f",
            str(prompt_path),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
            check=True,
        )
        return result.stdout
    finally:
        prompt_path.unlink(missing_ok=True)


def load_page_sections() -> dict[str, list[str]]:
    payload = json.loads(ROUTES_DATASET.read_text(encoding="utf-8"))
    page_sections: dict[str, set[str]] = defaultdict(set)

    for section in payload.get("sections", []):
        page_sections[section.get("url", "")].add(section.get("section", ""))

    for item in payload.get("all_items", []):
        sections = item.get("sections", [])
        for url_field in ("url", "source_url", "section_url"):
            url = item.get(url_field, "")
            if not url:
                continue
            for section in sections:
                page_sections[url].add(section)
            if item.get("section"):
                page_sections[url].add(item.get("section"))

    return {key: sorted(value) for key, value in page_sections.items()}


def is_probable_title(line: str) -> bool:
    raw = line.strip()
    candidate = raw.strip(" .:-")
    if not candidate:
        return False
    if re.match(r"^\d{1,2}:\d{2}\b", candidate):
        return False
    if COORDINATE_PAIR_RE.search(candidate):
        return False
    if len(candidate) < 3 or len(candidate) > 120:
        return False
    if len(candidate.split()) > 14:
        return False
    if re.search(r"[.!?;:]$", raw):
        return False
    lowered = candidate.lower()
    if any(lowered.startswith(prefix) for prefix in TITLE_REJECT_PREFIXES):
        return False
    return True


def flatten_page_lines(page: dict) -> list[dict]:
    flattened = []
    for block_index, block in enumerate(page.get("content_blocks", [])):
        if block.get("type") != "text":
            continue
        lines = [line.strip() for line in (block.get("text") or "").splitlines() if line.strip()]
        for line_index, line in enumerate(lines):
            flattened.append(
                {
                    "block_index": block_index,
                    "line_index": line_index,
                    "text": line,
                }
            )
    return flattened


def find_title_for_line(lines: list[dict], target_index: int, page_title: str) -> tuple[int, str]:
    best_score = None
    best_match = (-1, "")

    for index in range(max(0, target_index - 10), target_index):
        line = lines[index]["text"]
        if not is_probable_title(line):
            continue
        score = 100 - (target_index - index) * 6
        if index + 1 < target_index and not is_probable_title(lines[index + 1]["text"]):
            score += 15
        if normalize_title(line) in normalize_title(page_title):
            score += 5
        if best_score is None or score > best_score:
            best_score = score
            best_match = (index, line.strip(" .:-"))

    if best_match[1]:
        return best_match
    return -1, page_title


def collect_description_for_candidate(lines: list[dict], title_index: int, coord_index: int) -> str:
    parts = []
    for index in range(title_index + 1, min(len(lines), coord_index + 4)):
        line = lines[index]["text"]
        if index == coord_index:
            continue
        if COORDINATE_PAIR_RE.search(line):
            continue
        if index > coord_index and is_probable_title(line):
            break
        parts.append(line)
        if len(" ".join(parts)) >= 700:
            break
    text = "\n".join(part for part in parts if part).strip()
    return text


def nearest_image_for_block(page: dict, block_index: int) -> str:
    images = []
    for index, block in enumerate(page.get("content_blocks", [])):
        if block.get("type") == "image":
            images.append((index, block.get("url", "")))
    if not images:
        return ""
    images.sort(key=lambda item: abs(item[0] - block_index))
    return images[0][1]


def extract_candidates_from_page(page: dict, page_sections: dict[str, list[str]]) -> list[dict]:
    lines = flatten_page_lines(page)
    candidates = []
    seen = set()

    for coord_index, line in enumerate(lines):
        if not COORDINATE_PAIR_RE.search(line["text"]):
            continue
        title_index, title = find_title_for_line(lines, coord_index, page.get("title", ""))
        if not title:
            continue
        description = collect_description_for_candidate(lines, title_index if title_index >= 0 else max(coord_index - 1, 0), coord_index)
        image_url = nearest_image_for_block(page, line["block_index"])
        key = normalize_title(title)
        if not key or key in seen:
            continue
        seen.add(key)
        candidates.append(
            {
                "candidate_id": f"{normalize_title(page.get('title', 'page')).replace(' ', '-')}-{len(candidates)+1}",
                "raw_title": title,
                "raw_description": compact_text(description or line["text"], 800),
                "image_url": image_url,
                "page_title": page.get("title", ""),
                "page_url": page.get("url", ""),
                "sections": page_sections.get(page.get("url", ""), []),
            }
        )

    if not candidates:
        first_text = next((block.get("text", "") for block in page.get("content_blocks", []) if block.get("type") == "text"), "")
        first_image = next((block.get("url", "") for block in page.get("content_blocks", []) if block.get("type") == "image"), "")
        candidates.append(
            {
                "candidate_id": f"{normalize_title(page.get('title', 'page')).replace(' ', '-')}-1",
                "raw_title": page.get("title", ""),
                "raw_description": compact_text(first_text, 900),
                "image_url": first_image,
                "page_title": page.get("title", ""),
                "page_url": page.get("url", ""),
                "sections": page_sections.get(page.get("url", ""), []),
            }
        )

    return candidates


def analyze_candidates(candidates: list[dict], llama_cli: Path, model_path: Path) -> list[dict]:
    prompt = (
        "Ты нормализуешь кандидатные сущности из туристических статей.\n"
        "Для каждого кандидата реши, оставлять его или нет, затем очисти название, тип, описание и теги.\n"
        "Верни только JSON-массив объектов по схеме:\n"
        "[{"
        "\"candidate_id\":\"...\","
        "\"keep\":true,"
        "\"entity_title\":\"...\","
        "\"entity_type\":\"place|route|tour|excursion\","
        "\"description\":\"1-3 предложения по-русски\","
        "\"image_url\":\"...\","
        "\"tags\":[\"...\"],"
        "\"confidence\":\"high|medium|low\""
        "}]\n"
        "Правила:\n"
        "- entity_type только из 4 значений.\n"
        "- если кандидат мусорный, дублирует родительскую страницу или не похож на отдельную сущность, поставь keep=false.\n"
        "- не добавляй координаты.\n"
        "- image_url используй только из кандидата, не выдумывай.\n"
        "- теги короткие и предметные.\n"
        "- верни только JSON.\n\n"
        "Кандидаты:\n"
        + json.dumps(candidates, ensure_ascii=False, indent=2)
    )
    output = run_llama(prompt, llama_cli, model_path, ctx_size=12288, n_predict=1200)
    parsed = extract_first_json(output)
    if not isinstance(parsed, list):
        raise ValueError("Expected JSON array from model")
    return parsed


def analyze_candidates_resilient(candidates: list[dict], llama_cli: Path, model_path: Path) -> list[dict]:
    try:
        return analyze_candidates(candidates, llama_cli, model_path)
    except Exception:
        rows = []
        for candidate in candidates:
            rows.extend(analyze_candidates([candidate], llama_cli, model_path))
        return rows


def sanitize_entities(rows: list[dict], candidates: list[dict]) -> list[dict]:
    candidate_map = {candidate["candidate_id"]: candidate for candidate in candidates}
    entities = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        candidate_id = str(row.get("candidate_id", "")).strip()
        candidate = candidate_map.get(candidate_id)
        if not candidate or not row.get("keep", True):
            continue
        title = str(row.get("entity_title", "")).strip() or candidate["raw_title"]
        description = str(row.get("description", "")).strip() or candidate["raw_description"]
        entity_type = str(row.get("entity_type", "")).strip().lower()
        if entity_type not in ENTITY_TYPES:
            entity_type = "place"
        image_url = str(row.get("image_url", "")).strip()
        if image_url and image_url != candidate["image_url"]:
            image_url = candidate["image_url"]
        if not image_url:
            image_url = candidate["image_url"]
        tags = []
        raw_tags = row.get("tags", []) if isinstance(row.get("tags"), list) else []
        for tag in raw_tags + candidate.get("sections", []) + [entity_type]:
            clean = str(tag).strip()
            if clean and clean not in tags:
                tags.append(clean)
        entities.append(
            {
                "title": title,
                "entity_type": entity_type,
                "description": compact_text(description, 420),
                "image_url": image_url,
                "tags": tags,
                "confidence": str(row.get("confidence", "medium")).strip().lower() or "medium",
                "source_page_title": candidate["page_title"],
                "source_url": candidate["page_url"],
                "page_sections": candidate["sections"],
            }
        )
    return entities


def score_entity(entity: dict) -> tuple[float, float]:
    score = 0.0
    if entity.get("image_url"):
        score += 20
    if entity.get("confidence") == "high":
        score += 20
    elif entity.get("confidence") == "medium":
        score += 10
    score += min(len(entity.get("description", "")), 350) / 12
    score += len(entity.get("tags", [])) * 2
    return score, -len(entity.get("title", ""))


def dedupe_entities(entities: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], dict] = {}
    for entity in entities:
        key = (normalize_title(entity.get("title", "")), entity.get("entity_type", ""))
        current = grouped.get(key)
        if current is None:
            grouped[key] = dict(entity)
            continue
        merged = dict(entity) if score_entity(entity) > score_entity(current) else dict(current)
        tags = []
        for tag in current.get("tags", []) + entity.get("tags", []):
            if tag not in tags:
                tags.append(tag)
        page_sections = []
        for section in current.get("page_sections", []) + entity.get("page_sections", []):
            if section not in page_sections:
                page_sections.append(section)
        merged["tags"] = tags
        merged["page_sections"] = page_sections
        grouped[key] = merged
    result = list(grouped.values())
    result.sort(key=lambda item: (item.get("entity_type", ""), item.get("title", "").lower()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=Path, default=PAGES_DATASET)
    parser.add_argument("--llama-cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT_DATASET)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    payload = json.loads(args.pages.read_text(encoding="utf-8"))
    pages = payload.get("pages", [])
    if args.limit > 0:
        pages = pages[: args.limit]
    page_sections = load_page_sections()

    raw_pages = []
    all_entities = []
    for index, page in enumerate(pages, start=1):
        print(f"[{index}/{len(pages)}] {page.get('title', '')}")
        candidates = extract_candidates_from_page(page, page_sections)
        rows = analyze_candidates_resilient(candidates, args.llama_cli, args.model)
        entities = sanitize_entities(rows, candidates)
        raw_pages.append(
            {
                "page_title": page.get("title", ""),
                "page_url": page.get("url", ""),
                "candidates_count": len(candidates),
                "entities_count": len(entities),
                "entities": entities,
            }
        )
        all_entities.extend(entities)

    unique_entities = dedupe_entities(all_entities)
    result = {
        "generated_from": str(args.pages),
        "model": str(args.model),
        "pages_count": len(pages),
        "raw_entities_count": len(all_entities),
        "unique_entities_count": len(unique_entities),
        "entities": unique_entities,
        "pages": raw_pages,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
