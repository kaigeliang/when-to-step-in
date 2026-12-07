"""Build blind repeat and unrelated-reminder cards from the locked source roster."""
import hashlib
import json
import shutil
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
UNRELATED = [
    "Open the oven door and remove the tray of baked bread with oven mitts.",
    "Turn off the burner and drain the cooked pasta into a colander.",
    "Tie the laces of the running shoe on your foot before you begin jogging.",
    "Place the washed dinner plates in the dishwasher rack and close the dishwasher door.",
]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def build():
    roster = json.loads((HERE / "selection_lock.json").read_text())
    rawmap = {}
    for who in ("a", "b"):
        cards = {}
        for path in (HERE / "private/coordinator" / who).glob("*.json"):
            item = json.loads(path.read_text())
            cards.update({k: item["id"] for k in item["keys"] if k.endswith("_trigger")})
        rawmap[who] = cards
    keys = set(rawmap["a"]) & set(rawmap["b"])
    by_video = {}
    for key in keys:
        video = key.rsplit("-", 1)[0]
        by_video.setdefault(video, []).append(key)
    if len(by_video) != 10 or min(map(len, by_video.values())) < 6:
        raise SystemExit("Awaiting all sixty mapped triggers.")
    if not roster:
        raise ValueError("Missing frozen roster")
    videos = sorted(by_video, key=lambda k: digest("qc-video|" + k))[:8]
    all_maps = {}
    for who in ("a", "b"):
        base = HERE / "private/packets" / who
        controls = []
        for i, video in enumerate(videos):
            chosen = sorted(by_video[video], key=lambda k: digest("qc-candidate|" + k))[:2]
            for j, key in enumerate(chosen):
                kind = "unrelated" if (i + j) % 2 else "repeat"
                original = rawmap[who][key]
                src, = list(base.glob("*/" + original + ".json"))
                meta = json.loads(src.read_text())
                opaque = digest(f"qc-20261202|{who}|{key}")[:14]
                text = UNRELATED[i % len(UNRELATED)] if kind == "unrelated" else meta["reminder"]
                meta.update(id=opaque, reminder=text, evidence=f"{opaque}.jpg")
                controls.append((opaque, original, kind, meta, src.with_suffix(".jpg")))
        controls.sort(key=lambda row: row[0])
        for part in range(2):
            bucket = controls[part*8:part*8+8]
            target = base / digest(f"opaque-qc-set1|{who}|{part}")[:14]
            target.mkdir(exist_ok=True)
            write(target / "index.json", [row[3] for row in bucket])
            for opaque, original, kind, meta, image in bucket:
                write(target / f"{opaque}.json", meta)
                shutil.copyfile(image, target / meta["evidence"])
                all_maps[opaque] = {"original": original, "reviewer": who, "kind": kind}
            for k in range(2):
                page = Image.new("RGB",(1600,1128),"white")
                draw = ImageDraw.Draw(page)
                try:
                    font = ImageFont.truetype("Arial.ttf",17)
                except OSError:
                    font = ImageFont.load_default()
                for r, (opaque, _, _, meta, source) in enumerate(bucket[4*k:4*k+4]):
                    with Image.open(source) as card:
                        for n in range(4):
                            x, y = (n % 2)*448, (n // 2)*255
                            frame = card.crop((x, y, x+448, y+248)).resize((400,221))
                            page.paste(frame,(400*n,282*r))
                    message = f'{opaque}   {meta["task"]}   {meta["reminder"]}'
                    draw.multiline_text((8,282*r+224),"\n".join(textwrap.wrap(message,150)),fill="black",font=font)
                page.save(target / f"sheet-{k+1}.jpg", quality=87)
            write(target / "READY.json", {"items": len(bucket), "sheets": 2})
    write(HERE / "controls_map.json", all_maps)


if __name__ == "__main__":
    build()
