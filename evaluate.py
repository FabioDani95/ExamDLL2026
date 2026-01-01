"""
VALUTAZIONE FINALE (Test Set)
Simula l'esame finale per il modello.
1. Carica il modello salvato (best_model.pth).
2. Esegue predizioni sul Test Set (dati mai visti).
3. Calcola metriche professionali (Precision, Recall, Hamming Loss) usando Scikit-Learn.
"""
"""
VALUTAZIONE FINALE (Test Set)
Carica il modello addestrato e calcola le metriche su dati mai visti.
Rif: Lezione 3, Slide 40 ("Test your model")
"""
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, accuracy_score, hamming_loss
import numpy as np
import config
from src.dataset import CoffeeDataset
from src.model import SimpleCNN

def evaluate_model():
    # 1. SETUP
    # -------------------------------------------
    print(f"🚀 Avvio Valutazione su device: {config.DEVICE}")
    
    # Trasformazioni (Devono essere identiche a quelle di validazione!)
    test_transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
    ])

    # Carichiamo il Test Set
    # IMPORTANTE: shuffle=False perché vogliamo risultati deterministici e ordinati
    test_dataset = CoffeeDataset(config.TEST_CSV, config.IMAGES_DIR, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    # 2. CARICAMENTO MODELLO
    # -------------------------------------------
    # Inizializziamo l'architettura
    model = SimpleCNN(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    
    # Carichiamo i pesi (Weights) dal file .pth salvato
    # Rif: Lezione 3, Slide 42 ("Saving & Loading models")
    if not os.path.exists(config.MODEL_SAVE_PATH):
        print("❌ Errore: Nessun modello trovato. Esegui prima 'python train.py'!")
        return

    checkpoint = torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE)
    model.load_state_dict(checkpoint)
    
    # Mettiamo il modello in eval mode (blocca Dropout e BatchNorm)
    model.eval()
    print(f"✅ Modello caricato da: {config.MODEL_SAVE_PATH}")

    # 3. INFERENZA (PREDIZIONE)
    # -------------------------------------------
    all_targets = []
    all_predictions = []

    print("⏳ Elaborazione Test Set in corso...")
    
    with torch.no_grad(): # Nessun gradiente necessario (Lezione 5, Slide 15)
        for images, labels in test_loader:
            images = images.to(config.DEVICE)
            
            # Forward pass: otteniamo i Logits
            outputs = model(images)
            
            # --- APPLICAZIONE ATTIVAZIONE E SOGLIA ---
            # Poiché è Multi-Label, usiamo Sigmoid su ogni uscita indipendentemente
            probs = torch.sigmoid(outputs)
            
            # Se prob > 0.5 -> 1 (Presente), altrimenti 0 (Assente)
            preds = (probs > 0.5).float()

            # Spostiamo su CPU per usare Scikit-Learn
            all_targets.append(labels.cpu().numpy())
            all_predictions.append(preds.cpu().numpy())

    # Concateniamo tutti i batch in due grandi matrici numpy
    all_targets = np.vstack(all_targets)
    all_predictions = np.vstack(all_predictions)

    # 4. CALCOLO METRICHE
    # -------------------------------------------
    class_names = ['PlasticBody', 'Lever', 'WaterTank', 'DripTray', 'CapsuleContainer']
    
    print("\n" + "="*60)
    print("📊 REPORT DI CLASSIFICAZIONE (MULTI-LABEL)")
    print("="*60)
    
    # Report dettagliato (Precision, Recall, F1 per ogni componente)
    print(classification_report(all_targets, all_predictions, target_names=class_names, zero_division=0))
    
    print("-" * 30)
    
    # Exact Match Ratio (Subset Accuracy): 
    # La percentuale di macchine in cui abbiamo indovinato TUTTI i 5 componenti correttamente.
    exact_match = accuracy_score(all_targets, all_predictions)
    print(f"✅ Exact Match Ratio (Tutto perfetto): {exact_match:.2%}")
    
    # Hamming Loss:
    # La frazione di etichette predette in modo errato (più basso è meglio).
    # Esempio: se sbagli solo il serbatoio su 5 componenti, Hamming penalizza poco (0.2), 
    # mentre Exact Match penalizza tutto (0).
    h_loss = hamming_loss(all_targets, all_predictions)
    print(f"📉 Hamming Loss (Errore medio):      {h_loss:.4f} (Obiettivo: < 0.05)")
    print("="*60)

import os
if __name__ == "__main__":
    evaluate_model()