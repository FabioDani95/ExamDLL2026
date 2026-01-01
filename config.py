"""
PANNELLO DI CONTROLLO (Configurazione)
Questo file contiene tutte le costanti e gli iperparametri del progetto.
Modifica qui i percorsi, il Learning Rate, la Batch Size e il numero di epoche
per cambiare il comportamento del training senza toccare il codice logico.
PANNELLO DI CONTROLLO (Configurazione)
Gestisce iperparametri e percorsi.
Rif: Lezione 3, Slide 33 (Hyperparameters)
"""
import torch
import os

# --- HARDWARE ---
if torch.cuda.is_available():
    DEVICE = 'cuda'    # Per chi ha NVIDIA (Windows/Linux)
elif torch.backends.mps.is_available():
    DEVICE = 'mps'     # <--- ECCO IL SEGRETO PER IL TUO MAC! 🚀
else:
    DEVICE = 'cpu'     # Fallback sicuro (lento ma funziona sempre)

print(f"Sto usando il dispositivo: {DEVICE}")

# --- PERCORSI (PATHS) ---
BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')

TRAIN_CSV = os.path.join(DATA_DIR, 'train.csv')
VAL_CSV = os.path.join(DATA_DIR, 'val.csv')
TEST_CSV = os.path.join(DATA_DIR, 'test.csv')

CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
MODEL_SAVE_PATH = os.path.join(CHECKPOINT_DIR, 'best_model.pth')

# --- IPERPARAMETRI (HYPERPARAMETERS) ---
# Rif: Lezione 3, Slide 33
SEED = 42               # Per riproducibilità
NUM_CLASSES = 5         # I 5 componenti della macchinetta
IMG_SIZE = 224          # Dimensione standard per molte CNN
BATCH_SIZE = 32         # Numero di immagini per batch (Lezione 3, Slide 29)
LEARNING_RATE = 0.001   # Passo di apprendimento (Lezione 3, Slide 28)
EPOCHS = 20             # Numero di volte che vediamo tutto il dataset (Lezione 3, Slide 32)
