import re
import unicodedata

SCHOOLS = (
    "abiurazione", "ammaliamento", "divinazione", "evocazione", "illusione", "invocazione",
    "necromanzia", "trasmutazione", "abjuration", "conjuration", "divination", "enchantment",
    "evocation", "illusion", "necromancy", "transmutation",
)
SCHOOL = "|".join(SCHOOLS)
SPELL_METADATA = re.compile(
    rf"(?:trucchetto\s+di\s+(?:{SCHOOL})|(?:{SCHOOL})\s+di\s+\d|"
    rf"(?:{SCHOOL})\s+cantrip|cantrip\s+\(?(?:{SCHOOL})|\d+(?:st|nd|rd|th)[- ]level\s+(?:{SCHOOL}))",
    re.IGNORECASE,
)
NON_CONTENT = {"header", "footer", "number", "figure_title", "image"}


def normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def identify_spell_starts(blocks):
    starts = []
    for i, block in enumerate(blocks):
        if block["label"] not in {"paragraph_title", "text", "doc_title"}:
            continue
        lines = [line.strip() for line in block["text"].splitlines() if line.strip()]
        if not lines:
            continue
        title = lines[0]
        if len(title) > 85 or not title[0].isalpha() or ":" in title or SPELL_METADATA.match(title):
            continue
        if len(lines) > 1:
            metadata = lines[1]
        elif i + 1 < len(blocks):
            metadata = blocks[i + 1]["text"].lstrip()
        else:
            continue
        if SPELL_METADATA.match(metadata):
            starts.append((i, title))
    return starts


def spell_sections(pages):
    """Build whole spell entries from consecutive OCR blocks, without editing the OCR."""
    for offset, (page, blocks) in enumerate(pages):
        starts = identify_spell_starts(blocks)
        for position, (start, name) in enumerate(starts):
            last_on_page = position + 1 == len(starts)
            end = len(blocks) if last_on_page else starts[position + 1][0]
            contents = list(blocks[start:end])
            end_page = page
            if last_on_page and offset + 1 < len(pages):
                next_page, next_blocks = pages[offset + 1]
                next_starts = identify_spell_starts(next_blocks)
                # Prefix text on the next spell page can continue this entry.
                if next_page == page + 1 and next_starts:
                    continuation = next_blocks[:next_starts[0][0]]
                    continuation = [b for b in continuation if b["label"] == "text"]
                    if continuation:
                        contents.extend(continuation)
                        end_page = next_page
            body = "\n".join(" ".join(b["text"].split()) for b in contents if b["label"] not in NON_CONTENT)
            if body and normalize(name):
                yield normalize(name), page, end_page, body
