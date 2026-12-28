"""Isolated snapshot writer. The only input is framed JSON and contiguous RGB8 bytes."""
import json
import os
from pathlib import Path
import sys
from PIL import Image


def main():
    root = Path(sys.argv[1])
    width, quality = map(int, sys.argv[2:4])
    source = sys.stdin.buffer
    with (root/"events.jsonl").open("a", encoding="utf8", buffering=1) as log:
        for line in iter(source.readline, b""):
            event = json.loads(line)
            for camera, size in event.pop("_buffers",{}).items():
                w, h = size
                data = source.read(w*h*3)
                if len(data) != w*h*3:
                    return
                name = f"{event['id']}-{camera}.jpg"
                target = root/"frames"/name
                try:
                    image = Image.frombytes("RGB", (w,h), data)
                    if w > width:
                        image = image.resize((width,max(1,round(h*width/w))), Image.Resampling.BILINEAR)
                    tmp = target.with_suffix(".part")
                    image.save(tmp,format="JPEG",quality=quality)
                    os.replace(tmp,target)
                    event["views"][camera]["file"] = name
                except Exception as exc:
                    event["warning"] = "预览写入失败 "+type(exc).__name__
            log.write(json.dumps(event,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
