
from pathlib import Path
import torch
from ultralytics import YOLO

# Racine du projet
ROOT = Path(__file__).resolve().parents[1]

# Modèle pré-entraîné COCO
MODEL_PATH = ROOT / "yolov8n.pt"

# Dataset UA-DETRAC
DATA_PATH = ROOT / "uadetrac" / "data.yaml"

# Dossier de sauvegarde
RUNS_PATH = ROOT / "runs" / "detect"


if __name__ == "__main__":

    gpu = torch.cuda.is_available()

    print("GPU:", gpu)
    print("Modèle:", MODEL_PATH)
    print("Dataset:", DATA_PATH)

    # Vérification des chemins
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset introuvable : {DATA_PATH}")

    # Chargement du modèle pré-entraîné
    model = YOLO(str(MODEL_PATH))

    # Fine-tuning
    results = model.train(
        data=str(DATA_PATH),
        epochs=30 if gpu else 10,
        imgsz=640 if gpu else 416,
        batch=16 if gpu else 8,
        freeze=None if gpu else 10,
        device=0 if gpu else "cpu",
        patience=5,
        pretrained=True,
        project=str(RUNS_PATH),
        name="uadetrac_ft",
        exist_ok=False,
        workers=0
    )

    print("Fine-tuning terminé !")
    print("Résultats :", results.save_dir)
    print("Meilleur modèle :", Path(results.save_dir) / "weights" / "best.pt")
