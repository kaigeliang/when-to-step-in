"""Rebuild the blinded HoloAssist clearance audit from source videos and manifests."""
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def extract(container, stream, time):
    begin = stream.start_time or 0
    tick = int(time / stream.time_base) + begin
    container.seek(tick, stream=stream, backward=True, any_frame=False)
    chosen = None
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        if (frame.pts - begin) * frame.time_base > time:
            break
        chosen = frame
    if chosen is None:
        raise ValueError(f"Missing frame at {time}")
    im = chosen.to_image().convert("RGB")
    im.thumbnail((448,248), Image.Resampling.LANCZOS)
    return im, chosen.pts


def main():
    archive = ROOT / "reports/course-report-final-20261123"
    cases = read(archive / "e5_foveated_defer/defer_unoccluded_results.json")["records"]
    gold = {r["id"]:r for r in read(archive / "e2_human_gold/human_consensus_128.json")}
    mapping = []
    images = {}
    for case in cases:
        if not case["steps"][0]["occluded"]:
            continue
        base = gold[case["id"]]
        first = next((int(x["dt_s"]) for x in case["steps"][1:] if not x["occluded"]), None)
        display = Fraction(str(base["frames"][-1]["requested_s"]))
        targets = sorted({0, first if first is not None else 3, 3})
        source = ROOT / "data/send_head_supervision_validation/videos" / (case["video"] + ".mp4")
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            for dt in targets:
                internal = case["id"] + "_" + str(dt)
                card = Image.new("RGB",(896,510),"white")
                pts = []
                for j, age in enumerate((3,2,1,0)):
                    img, index = extract(container,stream,display+dt-age)
                    card.paste(img,((j%2)*448+(448-img.width)//2,(j//2)*255))
                    pts.append(index)
                path = HERE / "private/frames" / (digest(internal) + ".jpg")
                path.parent.mkdir(parents=True, exist_ok=True)
                card.save(path, quality=90)
                task = base["goal"].split(".")[0].strip()
                images[internal] = (path, task, case["text"])
                mapping.append({"key":internal,"case":case["id"],"video":case["video"],"dt":dt,
                                "first_clear_s":first,"nominal_display_s":float(display+dt),"pts":pts,
                                "time_base":str(stream.time_base),"video_sha256":base["video_sha256"]})
    assert len({r["case"] for r in mapping}) == 25
    for who in ("a","b"):
        named = {digest(f"aux-v1|{who}|{k}")[:14]:k for k in images}
        for j, (blind, internal) in enumerate(sorted(named.items())):
            batch = digest("extra-cards|" + who + "|" + str(j//8))[:14]
            path = HERE / "private/packets" / who / batch
            path.mkdir(parents=True,exist_ok=True)
            source, task, text = images[internal]
            (path / f"{blind}.jpg").write_bytes(source.read_bytes())
            write(path / f"{blind}.json", {"id":blind,"task":task,"reminder":text,"evidence":blind+".jpg"})
        for path in sorted((HERE / "private/packets" / who).iterdir()):
            cards = [read(path/f"{blind}.json") for blind in sorted(named) if (path/f"{blind}.json").exists()]
            write(path / "index.json",cards)
            for p in range(0,len(cards),4):
                group = cards[p:p+4]
                sheet = Image.new("RGB",(1600,282*len(group)),"white")
                draw=ImageDraw.Draw(sheet)
                for y, row in enumerate(group):
                    with Image.open(path / row["evidence"]) as pic:
                        for n in range(4):
                            left=(n%2)*448; top=(n//2)*255
                            sheet.paste(pic.crop((left,top,left+448,top+248)).resize((400,221)),(n*400,282*y))
                    draw.text((4,282*y+225),row["id"]+"   "+row["reminder"],fill="black",font=ImageFont.load_default(size=17))
                sheet.save(path/f"sheet-{p//4+1}.jpg",quality=88)
            write(path/"READY.json",{"items":len(cards)})
        write(HERE / ("mapping_"+who+".json"), named)
    write(HERE/"endpoint_ledger.json",mapping)


if __name__ == "__main__":
    main()
