# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare a deterministic color/shape VQA dataset in the official ErnieKit format."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


def prepare_data(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    rows = []
    colors = {"red": "#e53935", "blue": "#1e88e5", "green": "#43a047", "yellow": "#fdd835"}
    for repeat in range(14):
        for shape in ("circle", "square"):
            for color, fill in colors.items():
                image = Image.new("RGB", (224, 224), "white")
                draw = ImageDraw.Draw(image)
                offset = repeat % 7
                box = (40 + offset, 40 + offset, 180 - offset, 180 - offset)
                (draw.ellipse if shape == "circle" else draw.rectangle)(box, fill=fill)
                path = images / f"{len(rows):03d}.png"
                image.save(path)
                rows.append(
                    {
                        "image_info": [{"matched_text_index": 0, "image_url": str(path)}],
                        "text_info": [
                            {"text": f"What color is the {shape}?", "tag": "mask"},
                            {"text": color, "tag": "no_mask"},
                        ],
                    }
                )
    (output / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    first = rows[0]
    (output / "infer.json").write_text(
        json.dumps(
            {
                "image": first["image_info"][0]["image_url"],
                "question": first["text_info"][0]["text"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(images.glob("*.png"))}
    (output / "images.sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(rows)} samples in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare_data(parser.parse_args().output)
