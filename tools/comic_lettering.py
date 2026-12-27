"""Append a fixed dialogue strip to numbered comic PNGs. Never modify the art."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont


class Lettering:
    """Match longer names first, e.g. 剑阁 before 剑, without changing the script."""
    def __init__(self, layout):
        self.terms = {term: group["color"] for group in layout.get("terms", {}).values()
                      for term in group["terms"]}
        self.terms.update(dict.fromkeys(layout.get("plain_terms", [])))
        keys = sorted(self.terms, key=len, reverse=True)
        self.pattern = re.compile("|".join(map(re.escape, keys))) if keys else None

    def runs(self, text, default):
        pos = 0
        if self.pattern:
            for hit in self.pattern.finditer(text):
                if hit.start() > pos:
                    yield text[pos:hit.start()], default
                yield hit.group(), self.terms[hit.group()] or default
                pos = hit.end()
        if pos < len(text):
            yield text[pos:], default

    def write(self, draw, xy, text, font, default, anchor="lm"):
        x, y = xy
        if anchor[0] == "r":
            x -= font.getlength(text)
        for run, color in self.runs(text, default):
            draw.text((round(x), y), run, fill=color, font=font,
                      anchor="l" + anchor[1])
            x += font.getlength(run)


def lines_for_page(dialogue, font, width):
    lines = []
    for speaker, speech in dialogue:
        for line in speech.splitlines():
            while line:
                end = min(len(line), int(width / font.size))
                while end and font.getlength(line[:end]) > width:
                    end -= 1
                while end and (line[end:end + 1] in tuple("。，？！：、”」）…") or
                               line[end - 1] in "（“「"):
                    end -= 1
                if not end:
                    raise ValueError(f"Cannot fit {line!r}")
                lines.append((speaker, line[:end]))
                line = line[end:]
                speaker = ""
    return lines


def draw_contents(draw, entries, layout, width, height):
    """Place the opening-page numbers in two centered rows on the black strip."""
    label = ImageFont.truetype(layout["speaker_font"], layout["speaker_size"])
    number = ImageFont.truetype(layout["font"], layout["font_size"])
    columns = (len(entries) + 1) // 2
    if not columns:
        raise ValueError("Empty contents")
    cell = (width - 2 * layout["margin"]) / columns
    for idx, (who, page_no) in enumerate(entries):
        row, col = divmod(idx, columns)
        count = min(columns, len(entries) - row * columns)
        x = width / 2 + (col - (count - 1) / 2) * cell
        y = height + layout["strip"] * (row + 0.5) / 2
        if max(label.getlength(who), number.getlength(page_no)) >= cell:
            raise ValueError(f"Contents label too long: {who}")
        draw.text((x, y - 30), who, fill=layout["colors"]["default"], font=label, anchor="mm")
        draw.text((x, y + 25), page_no, fill="white", font=number, anchor="mm")


def draw_card(output, entry, layout, lettering):
    """Typeset an intertitle with editorial line breaks and paragraph spacing."""
    width, height = output.size
    x = round(width * .085)
    title = ImageFont.truetype(layout["speaker_font"], layout["speaker_size"] + 4)
    body = ImageFont.truetype(layout.get("card_font", layout["font"]), layout["font_size"] + 4)
    rows = [(entry["heading"], title, layout["colors"]["default"], 3 * body.size)]
    for line in entry["card"].splitlines():
        rows.append((line, body, "#f7f2e9", round(body.size * (1.85 if line else .85))))
    y = (height - sum(row[3] for row in rows)) // 2
    draw = ImageDraw.Draw(output)
    if y < x:
        raise ValueError("Intertitle too tall")
    for text, font, color, advance in rows:
        if font.getlength(text) > width - 2 * x:
            raise ValueError(f"Check intertitle line breaks: {text!r}")
        lettering.write(draw, (x, y + font.size), text, font, color, anchor="ls")
        y += advance
    if entry.get("legend"):
        if y > height - 230:
            raise ValueError("No room for the color key")
        groups = [group for group in layout["terms"].values() if group["terms"]]
        draw.line((x, height - 218, width - x, height - 218), fill="#484342", width=2)
        for i, group in enumerate(groups):
            center = x + (width - 2 * x) * (i + .5) / len(groups)
            draw.text((center, height - 144), group["label"], font=title,
                      fill=group["color"], anchor="mm")


def draw_map(output, path, entry, layout, lettering):
    """Lay out the existing atlas plate and route above the normal dialogue strip."""
    w, h = output.width, layout["art_height"]
    draw = ImageDraw.Draw(output)
    title = ImageFont.truetype(layout["speaker_font"], layout["font_size"] + 14)
    label = ImageFont.truetype(layout["font"], layout["font_size"])
    heading = entry["heading"]
    lettering.write(draw, ((w - title.getlength(heading)) / 2, h * .085),
                    heading, title, "#f7f2e9")
    with Image.open(path) as plate:
        plate.thumbnail((w, int(h * .58)), Image.Resampling.LANCZOS)
        output.paste(plate, ((w - plate.width) // 2, round(h * .43 - plate.height / 2)))
    route = "  →  ".join(entry["route"])
    length = label.getlength(route)
    if length > w - 2 * layout["margin"]:
        raise ValueError("Map route too wide")
    draw.text((w / 2, h * .79), entry["route_label"], font=label, fill="#c9c3bc", anchor="mm")
    lettering.write(draw, ((w - length) / 2, h * .87), route, label, "#f7f2e9")
    draw.line((70, h - 30, w - 70, h - 30), fill="#484342", width=2)


def draw_profile(draw, profile, layout, lettering, width, height):
    """Set a character name, affiliation and short bio inside the usual strip."""
    x = layout["margin"] + 16
    available = width - 2 * x
    title = ImageFont.truetype(layout["speaker_font"], round(layout["font_size"] * 1.42))
    detail = ImageFont.truetype(layout["font"], layout["speaker_size"] + 5)
    name, info = profile["name"], profile["detail"]
    if title.getlength(name) + detail.getlength(info) + x > available:
        raise ValueError(f"Profile header too wide: {name}")
    strip = layout["strip"]
    rule = height + round(strip * .38)
    y = height + round(strip * .2)
    lettering.write(draw, (x, y), name, title, "white")
    lettering.write(draw, (width - x, y), info, detail, layout["colors"]["default"], "rm")
    draw.line((x, rule, width - x, rule), fill="#485456", width=2)
    for size in range(layout["font_size"], layout["min_size"] - 1, -1):
        body = ImageFont.truetype(layout["font"], size)
        rows = lines_for_page([("", profile["bio"])], body, available)
        dy = size + layout["leading"]
        if len(rows) * dy <= height + strip - rule - 16:
            break
    else:
        raise ValueError(f"Profile bio too long: {name}")
    center = (rule + height + strip) / 2
    for i, (_, row) in enumerate(rows):
        y = round(center + (i - (len(rows) - 1) / 2) * dy)
        lettering.write(draw, (x, y), row, body, "#f7f2e9")


def art_key(chapter, page):
    """Use a dedicated insert when present, otherwise reuse the numbered page."""
    return page if (chapter / "notext" / f"{page}.png").is_file() else page[:3]


def render(chapter, page, dialogue, layout):
    lettering = Lettering(layout)
    source = chapter / "notext" / f"{art_key(chapter, page)}.png"
    special = isinstance(dialogue, dict) and ("card" in dialogue or "map" in dialogue)
    with Image.open(source) as art:
        width, height = art.size
        if height != layout["art_height"] or width >= height:
            raise ValueError(f"{source}: check portrait size {art.size}")
        strip = layout["strip"]
        output = Image.new("RGB", (width, height + strip), "black")
        if not special:
            output.paste(art.convert("RGB"))
    name = ImageFont.truetype(layout["speaker_font"], layout["speaker_size"])
    draw = ImageDraw.Draw(output)
    if isinstance(dialogue, dict):
        if "card" in dialogue:
            draw_card(output, dialogue, layout, lettering)
        elif "map" in dialogue:
            draw_map(output, chapter / dialogue["map"], dialogue, layout, lettering)
        elif "profile" in dialogue:
            draw_profile(draw, dialogue["profile"], layout, lettering, width, height)
        else:
            draw_contents(draw, dialogue["contents"], layout, width, height)
        dialogue = dialogue.get("lines", [])
    x, margin = layout["indent"], layout["margin"]
    for size in range(layout["font_size"], layout["min_size"] - 1, -1):
        font = ImageFont.truetype(layout["font"], size)
        lines = lines_for_page(dialogue, font, width - x - margin)
        dy = size + layout["leading"]
        if len(lines) * dy <= strip - 24:
            break
    else:
        raise ValueError(f"{page}: dialogue too long for fixed strip")
    top = height + (strip - len(lines) * dy) / 2
    for i, (who, words) in enumerate(lines):
        y = round(top + (i + 0.5) * dy)
        if name.getlength(who) > x - margin - 14:
            raise ValueError(f"{page}: speaker label too long")
        color = layout["colors"].get(who, layout["colors"]["default"])
        lettering.write(draw, (x - 25, y), who, name, color, "rm")
        lettering.write(draw, (x, y), words, font, "white")
    target = chapter / "work" / f"{page}.png"
    target.parent.mkdir(exist_ok=True)
    output.save(target, compress_level=2)
    print(f"{page}  {len(lines)} lines  {size}px")


def release(chapter, captions):
    """Give the offline HTML reader and CBZ the same ordered set of screens."""
    screens = []
    archive = chapter / f"{chapter.parent.name}-{chapter.name}.cbz"
    scratch = archive.with_suffix(".cbz.tmp")
    with ZipFile(scratch, "w") as book:
        for pos, key in enumerate(sorted(captions), 1):
            entry = captions[key]
            image = chapter / "work" / f"{key}.png"
            book.write(image, f"{pos:03}.png")
            plate = entry.get("map") if isinstance(entry, dict) else None
            if plate:
                alt = entry["heading"] + "　" + " → ".join(entry["route"])
                alt += "\n" + " ".join(f"{who}　{speech}" for who, speech in entry["lines"])
            elif isinstance(entry, list):
                alt = " ".join(f"{who}　{speech}" for who, speech in entry)
            elif "card" in entry:
                alt = entry["heading"] + "\n" + entry["card"]
            elif "profile" in entry:
                profile = entry["profile"]
                alt = profile["name"] + "　" + profile["detail"] + "\n" + profile["bio"]
            else:
                alt = " ".join(" ".join(item) for item in entry["contents"])
            is_card = isinstance(entry, dict) and "card" in entry
            screens.append(dict(id=key, art=None if is_card or plate else art_key(chapter, key),
                                version=hashlib.sha256(image.read_bytes()).hexdigest()[:12],
                                alt=alt))
            if plate:
                screens[-1]["map"] = plate
    data = json.dumps(screens, ensure_ascii=False, indent=2)
    (chapter / "screens.js").write_text(f"const screens = {data};\n", encoding="utf-8")
    scratch.replace(archive)
    print(f"{archive}: {len(screens)} screens")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--page", action="append", type=int, help="Art page, including continuations")
    group.add_argument("--release", action="store_true", help="Rebuild the reading list and CBZ")
    args = parser.parse_args()
    chapter = args.chapter
    layout = json.loads((chapter.parents[1] / "layout.json").read_text("utf-8"))
    captions = json.loads((chapter / "dialogue.json").read_text("utf-8"))
    selected = {f"{i:03}" for i in args.page} if args.page else None
    if selected and selected - captions.keys():
        parser.error(f"Unknown pages: {sorted(selected - captions.keys())}")
    pages = [key for key in sorted(captions) if not selected or key[:3] in selected]
    for page in pages:
        if not re.fullmatch(r"[0-9]{3}[a-z]?", page) or page[:3] not in captions:
            parser.error(f"Unknown page {page}")
        render(chapter, page, captions[page], layout)
    if args.release:
        release(chapter, captions)


if __name__ == "__main__":
    main()
