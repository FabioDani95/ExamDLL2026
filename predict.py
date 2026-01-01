"""
INFERENZA SINGOLA (Demo)
Script per l'uso nel mondo reale.
fa la foto con la webcam (stesse impostazioni di data collector), carica e usa il modello per fare la predizione (come fatto da evaluate.py)
non salva la foto ma stampa a video quali componenti sono presenti o mancanti (esito del evaluate.py)
"""

import os
import time

import cv2
import torch
from PIL import Image
from torchvision import transforms

import config
from src.model import SimpleCNN

COMPONENTI = [
    "Plastic Body (Scocca Principale)",
    "Lever (Leva)",
    "Water Tank (Serbatoio Acqua)",
    "Drip Tray (Vassoio Raccogligocce)",
    "Capsule Container (Contenitore Capsule)",
]

TRANSFORM = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
])


def load_model():
    """Carica i pesi salvati e restituisce il modello pronto a fare inferenza."""
    if not os.path.exists(config.MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"Nessun modello trovato in {config.MODEL_SAVE_PATH}. Esegui prima train.py"
        )

    model = SimpleCNN(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    checkpoint = torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE)
    model.load_state_dict(checkpoint)
    model.eval()
    print(f"✅ Modello caricato da {config.MODEL_SAVE_PATH} su device {config.DEVICE}")
    return model


def capture_frame_from_camera():
    """
    Apre la webcam (stessa logica di data_collector) e cattura un singolo frame.
    Restituisce l'immagine come array numpy BGR oppure None se fallisce.
    """
    camera_id = 0
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("⚠️ Camera 0 non disponibile, provo Camera 1...")
        camera_id = 1
        cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("❌ ERRORE: Nessuna webcam rilevata.")
        return None

    try:
        print("\n" + "=" * 50)
        print("🚀 Preparati allo scatto singolo (demo tempo reale)")
        print("⚠️ Mantieni la macchinetta stabile e ben illuminata!")
        print("=" * 50)
        time.sleep(1)
        for count in ["3", "2", "1... VIA! 📸"]:
            print(count)
            time.sleep(1)

        ret, frame = cap.read()
        if not ret:
            print("❌ Errore durante la lettura del frame.")
            return None

        # Mostra un'anteprima veloce dello scatto per conferma
        cv2.imshow("Anteprima scatto", frame)
        cv2.waitKey(500)
        cv2.destroyAllWindows()
        return frame
    finally:
        cap.release()
        cv2.destroyAllWindows()


def preprocess_frame(frame):
    """Converte il frame OpenCV in tensore pronto per il modello."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    tensor = TRANSFORM(pil_image).unsqueeze(0)  # shape: (1, C, H, W)
    return tensor.to(config.DEVICE)


def run_inference(model, input_tensor):
    """Esegue la forward pass e restituisce le probabilità Sigmoid."""
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
    return probs


def print_results(probabilities):
    """Formatta e stampa lo stato di ciascun componente."""
    print("\n" + "=" * 60)
    print("🧪 RISULTATO INFERENZA SINGOLA")
    print("=" * 60)
    for comp, prob in zip(COMPONENTI, probabilities):
        status = "✅ Presente" if prob >= 0.5 else "⚠️ Mancante"
        print(f"{comp:<45} -> {status} (conf: {prob:.2%})")
    print("=" * 60)


def main():
    try:
        model = load_model()
    except FileNotFoundError as err:
        print(err)
        return

    frame = capture_frame_from_camera()
    if frame is None:
        print("Operazione annullata.")
        return

    tensor = preprocess_frame(frame)
    probabilities = run_inference(model, tensor)
    print_results(probabilities)


if __name__ == "__main__":
    main()
