import os
import pandas as pd
from sklearn.model_selection import train_test_split

# CONFIGURAZIONE
DATA_DIR = 'data'
RAW_FILE = os.path.join(DATA_DIR, 'dataset_raw.csv')

# Output files
TRAIN_FILE = os.path.join(DATA_DIR, 'train.csv')
VAL_FILE = os.path.join(DATA_DIR, 'val.csv')
TEST_FILE = os.path.join(DATA_DIR, 'test.csv')

def split_dataset():
    # 1. Controlla se abbiamo dati raccolti
    if not os.path.exists(RAW_FILE):
        print(f"❌ Errore: Non trovo il file {RAW_FILE}. Hai lanciato data_collector.py?")
        return

    print(f"📂 Leggo il dataset completo da: {RAW_FILE}")
    df = pd.read_csv(RAW_FILE)
    
    total_images = len(df)
    print(f"📊 Totale immagini trovate: {total_images}")

    if total_images < 10:
        print("⚠️  Attenzione: Hai poche foto! Raccogline almeno un centinaio.")

    # 2. Divisione (Shuffle automatico grazie a train_test_split)
    # Prima separiamo il Test (15%) dal resto (85%)
    train_val_df, test_df = train_test_split(df, test_size=0.15, random_state=42, shuffle=True)
    
    # Poi separiamo il resto in Train (70% del totale originale) e Val (15% del totale originale)
    # Matematicamente: 0.15 / 0.85 = ~0.176
    train_df, val_df = train_test_split(train_val_df, test_size=0.1765, random_state=42, shuffle=True)

    # 3. Salvataggio
    train_df.to_csv(TRAIN_FILE, index=False)
    val_df.to_csv(VAL_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print("\n✅ Dataset diviso e salvato correttamente!")
    print(f"   🔹 Training Set:   {len(train_df)} immagini -> {TRAIN_FILE}")
    print(f"   🔹 Validation Set: {len(val_df)} immagini -> {VAL_FILE}")
    print(f"   🔹 Test Set:       {len(test_df)} immagini -> {TEST_FILE}")
    print("\nOra puoi lanciare 'python train.py'!")

if __name__ == "__main__":
    split_dataset()
    