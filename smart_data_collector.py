import cv2
import csv
import os
import time
from datetime import datetime

# --- CONFIGURAZIONE OTTIMIZZATA ---
NUM_FOTO_PER_BATCH = 3   # Pochi scatti per evitare ridondanza
DELAY_TRA_FOTO = 0.2     # Pausa (secondi) per variare il rumore del sensore
DATA_DIR = 'data'
IMG_DIR = os.path.join(DATA_DIR, 'images')
CSV_FILE = os.path.join(DATA_DIR, 'dataset_raw.csv')

# Definizione delle 8 configurazioni basate sulla tua tabella
CONFIGURAZIONI = [
    {"id": 1, "labels": [1, 1, 1, 1, 1], "desc": "TUTTO COMPLETO"},
    {"id": 2, "labels": [1, 1, 0, 0, 0], "desc": "SOLO SCHELETRO (Rimuovi tutto il rimovibile)"},
    {"id": 3, "labels": [1, 1, 1, 0, 0], "desc": "SOLO SERBATOIO"},
    {"id": 4, "labels": [1, 1, 0, 1, 0], "desc": "SOLO VASSOIO"},
    {"id": 5, "labels": [1, 1, 0, 0, 1], "desc": "SOLO CONTENITORE CAPSULE"},
    {"id": 6, "labels": [1, 1, 1, 1, 0], "desc": "MANCANO SOLO LE CAPSULE"},
    {"id": 7, "labels": [1, 1, 1, 0, 1], "desc": "MANCA SOLO IL VASSOIO"},
    {"id": 8, "labels": [1, 1, 0, 1, 1], "desc": "MANCA SOLO IL SERBATOIO"},
]

CSV_HEADER = ['filename', 'plastic_body', 'lever', 'water_tank', 'drip_tray', 'capsule_container']

def setup_directories():
    if not os.path.exists(IMG_DIR):
        os.makedirs(IMG_DIR, exist_ok=True)
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)

def get_camera():
    for idx in [0, 1, 2]:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            return cap
    return None

def main():
    setup_directories()
    cap = get_camera()
    if cap is None:
        print("❌ ERRORE: Nessuna camera rilevata.")
        return

    print("\n" + "="*60)
    print("🚀 SMART COLLECTOR: CAMERA FISSA / COMPONENTI VARIABILI")
    print(f"Batch: {NUM_FOTO_PER_BATCH} foto | Delay: {DELAY_TRA_FOTO}s")
    print("="*60)

    try:
        keep_going = True
        while keep_going:
            for config in CONFIGURAZIONI:
                print(f"\n👉 STEP {config['id']}/8: {config['desc']}")
                print("   Sposta la camera se necessario, poi premi 'S' per scattare.")
                
                # Live Preview
                while True:
                    ret, frame = cap.read()
                    if not ret: break

                    display = frame.copy()
                    # Overlay informativo
                    cv2.rectangle(display, (0, 0), (640, 40), (0, 0, 0), -1)
                    cv2.putText(display, f"{config['desc']}", (10, 25), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    cv2.imshow('DATA COLLECTOR (S=Scatta, Q=Esci)', display)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('s'):
                        # Esecuzione scatti batch con delay
                        for i in range(NUM_FOTO_PER_BATCH):
                            ret, frame = cap.read()
                            if ret:
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                                filename = f"img_{timestamp}.jpg"
                                filepath = os.path.join(IMG_DIR, filename)
                                
                                cv2.imwrite(filepath, frame)
                                with open(CSV_FILE, mode='a', newline='') as f:
                                    writer = csv.writer(f)
                                    writer.writerow([filename] + config['labels'])
                                
                                print(f"   📸 {i+1}/{NUM_FOTO_PER_BATCH} salvata.")
                                time.sleep(DELAY_TRA_FOTO) 
                        break 
                    
                    elif key == ord('q'):
                        return

            print("\n" + "="*60)
            risposta = input("🏁 Giro completo! Vuoi fare un altro giro (cambia angolazione)? (s/n): ")
            if risposta.lower() != 's':
                keep_going = False

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Fine sessione. Dati salvati in {CSV_FILE}")

if __name__ == "__main__":
    main()