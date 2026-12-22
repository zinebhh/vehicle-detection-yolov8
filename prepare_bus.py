import yaml
from pathlib import Path

root = Path("uadetrac").resolve()
imgs, bus = [], []
for img in sorted((root / "train" / "images").glob("*.jpg")):
    lab = root / "train" / "labels" / (img.stem + ".txt")
    if lab.exists():
        imgs.append(str(img))
        if any(l.startswith("0 ") for l in lab.read_text().splitlines()):
            bus.append(str(img))

print("images:", len(imgs), "| avec bus:", len(bus))
Path("train_bus.txt").write_text("\n".join(imgs + bus * 4))
cfg = yaml.safe_load(Path("data_vehicules.yaml").read_text(encoding="utf-8-sig"))
cfg["train"] = str(Path("train_bus.txt").resolve())
Path("data_bus.yaml").write_text(yaml.safe_dump(cfg))
