import cv2
import csv
import os
import time
from datetime import datetime

# --- CONFIGURAZIONE ---
DATA_DIR = 'data'
IMG_DIR = os.path.join(DATA_DIR, 'images')
CSV_FILE = os.path.join(DATA_DIR, 'dataset_raw.csv') # Usiamo un nome temporaneo/raw

# Lista dei componenti nell'ordine esatto richiesto dal tuo modello
COMPONENTI = [
    "Plastic Body (Scocca Principale)",
    "Lever (Leva)",
    "Water Tank (Serbatoio Acqua)",
    "Drip Tray (Vassoio Raccogligocce)",
    "Capsule Container (Contenitore Capsule)"
]

# Intestazione CSV (deve combaciare con dataset.py)
CSV_HEADER = ['filename', 'plastic_body', 'lever', 'water_tank', 'drip_tray', 'capsule_container']

def setup_directories():
    if not os.path.exists(IMG_DIR):
        os.makedirs(IMG_DIR)
        print(f"📁 Creata cartella immagini: {IMG_DIR}")
    
    # Se il CSV non esiste, crealo con l'intestazione
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
        print(f"📝 Creato nuovo file CSV: {CSV_FILE}")

def get_user_configuration():
    print("\n" + "="*50)
    print("🛠  CONFIGURAZIONE ETICHETTE PER QUESTA SESSIONE")
    print("="*50)
    print("Per ogni componente, inserisci:")
    print("   1 -> PRESENTE")
    print("   0 -> ASSENTE (Mancante)")
    print("-" * 50)
    
    current_labels = []
    
    for comp in COMPONENTI:
        while True:
            val = input(f"👉 {comp}: ")
            if val in ['0', '1']:
                current_labels.append(int(val))
                break
            print("❌ Errore: Inserisci solo 0 o 1.")
            
    return current_labels

def main():
    setup_directories()
    
    # 1. Configurazione Etichette
    labels = get_user_configuration()
    
    print("\n" + "-"*50)
    print(f"✅ Configurazione salvata: {labels}")
    print("-" * 50)

    # 2. Configurazione Quantità
    while True:
        try:
            num_photos = int(input("📸 Quante foto vuoi scattare in questa sessione? (es. 100): "))
            if num_photos > 0:
                break
        except ValueError:
            print("❌ Inserisci un numero valido.")

    # 3. Inizializzazione Camera
    # Su Mac, prova index 0, 1 o 2 se la RealSense non parte subito.
    # Spesso 0 è la webcam integrata e 1 è quella USB.
    camera_id = 0 
    cap = cv2.VideoCapture(camera_id)
    
    # Tentativo di fallback se la camera 0 non va o non è quella giusta
    if not cap.isOpened():
        print("⚠️ Camera 0 non trovata, provo Camera 1...")
        camera_id = 1
        cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("❌ ERRORE CRITICO: Nessuna camera rilevata via USB.")
        return

    print("\n" + "="*50)
    print(f"🚀 AVVIO TRA 3 SECONDI...")
    print("⚠️  IMPORTANTE: Muovi lentamente la macchinetta mentre scatto!")
    print("="*50)
    time.sleep(1)
    print("3...")
    time.sleep(1)
    print("2...")
    time.sleep(1)
    print("1... VIA! 📸")

    count = 0
    
    while count < num_photos:
        ret, frame = cap.read()
        if not ret:
            print("❌ Errore lettura frame camera")
            break

        # Visualizza a schermo cosa vede la camera (utile per inquadrare)
        cv2.imshow('RealSense Collector (Premi Q per interrompere)', frame)

        # Genera nome file univoco
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"img_{timestamp}.jpg"
        filepath = os.path.join(IMG_DIR, filename)

        # Salva Immagine
        cv2.imwrite(filepath, frame)

        # Salva nel CSV
        with open(CSV_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            # Scrive: nomefile, label1, label2, ...
            writer.writerow([filename] + labels)

        count += 1
        print(f"📸 Scatto {count}/{num_photos} -> Salvato.")

        # Pausa per permetterti di muovere l'oggetto (0.5 secondi)
        time.sleep(0.5)

        # Uscita forzata con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n🛑 Interrotto dall'utente.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n" + "="*50)
    print(f"🎉 SESSIONE COMPLETATA. {count} foto salvate in {IMG_DIR}")
    print(f"📝 Dati aggiunti a {CSV_FILE}")
    print("="*50)

if __name__ == "__main__":
    main()
    