"""
GENERATORE DATI FITTIZI (Debug)
Script di utilità per creare immagini nere e CSV casuali.
Serve ESCLUSIVAMENTE per testare che il codice (train, val, test) funzioni
senza errori software prima di avere a disposizione le foto reali.
"""
import os
import random
import csv
from PIL import Image

# Configurazione
NUM_IMAGES = 1
# Divisione: 70 Train, 15 Val, 15 Test
SPLIT_TRAIN = 70
SPLIT_VAL = 15
# Il resto (15) sarà Test

IMG_SIZE = (224, 224)
DATA_DIR = 'data'
IMG_DIR = os.path.join(DATA_DIR, 'images')

# Intestazione del CSV
HEADER = ['filename', 'plastic_body', 'lever', 'water_tank', 'drip_tray', 'capsule_container']

def generate_data():
    # 1. Crea le cartelle se non esistono
    os.makedirs(IMG_DIR, exist_ok=True)
    print(f"📁 Creata/Verificata cartella: {IMG_DIR}")

    all_rows = []

    # 2. Genera Immagini e Dati
    print("📸 Generazione immagini in corso...")
    for i in range(1, NUM_IMAGES + 1):
        filename = f"image{i}.jpg"
        filepath = os.path.join(IMG_DIR, filename)
        
        # Crea un'immagine nera vuota
        img = Image.new('RGB', IMG_SIZE, color='black')
        img.save(filepath)
        
        # Genera etichette casuali (0 o 1)
        labels = [random.randint(0, 1) for _ in range(5)]
        row = [filename] + labels
        all_rows.append(row)

    print(f"✅ Generate {NUM_IMAGES} immagini dummy.")

    # 3. Dividi in Train, Val e Test (Slicing delle liste)
    # Da 0 a 70 -> Train
    train_rows = all_rows[:SPLIT_TRAIN]
    # Da 70 a 85 (70+15) -> Val
    val_rows = all_rows[SPLIT_TRAIN : SPLIT_TRAIN + SPLIT_VAL]
    # Da 85 alla fine -> Test
    test_rows = all_rows[SPLIT_TRAIN + SPLIT_VAL:]

    # 4. Scrivi i 3 file CSV
    create_csv('train.csv', train_rows)
    create_csv('val.csv', val_rows)
    create_csv('test.csv', test_rows)

def create_csv(filename, rows):
    path = os.path.join(DATA_DIR, filename)
    with open(path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"📝 Creato file: {path} ({len(rows)} righe)")

if __name__ == "__main__":
    generate_data()