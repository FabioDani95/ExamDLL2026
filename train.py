"""
SCRIPT DI ADDESTRAMENTO (Training Loop)
Questo è il "motore" che insegna al modello.
1. Carica i dati di Training e Validation.
2. Esegue i cicli di apprendimento (Epochs): Forward -> Loss -> Backward.
3. Monitora la Loss di validazione e salva il modello migliore in 'checkpoints/'.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import random
import numpy as np

# Importiamo i nostri moduli custom
import config
from src.dataset import CoffeeDataset
from src.model import SimpleCNN

def train_model():
    # 1. SETUP INIZIALE ROBUSTO
    # -------------------------------------------
    seed = config.SEED
    
    # 1. Seed per Python "random" (usato raramente in DL, ma non si sa mai)
    random.seed(seed)
    
    # 2. Seed per Numpy (usato da Scikit-Learn e trasformazioni immagini)
    np.random.seed(seed)
    
    # 3. Seed per PyTorch (pesi e shuffling)
    torch.manual_seed(seed)
    
    # 4. Se usassi CUDA (GPU NVIDIA), servirebbero anche queste righe:
    # torch.cuda.manual_seed(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    
    print(f"🚀 Avvio Training su device: {config.DEVICE}")

    # 2. PREPARAZIONE DATI (Data Augmentation & Loader)
    # -------------------------------------------
    # Trasformiamo le immagini in Tensori (Lezione 5, Slide 41)
    # Qui potremmo aggiungere Data Augmentation in futuro (Lezione 2, Slide 7)
    train_transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
    ])

    # Istanziamo il Dataset (Lezione 3, Slide 25)
    train_dataset = CoffeeDataset(config.TRAIN_CSV, config.IMAGES_DIR, transform=train_transform)
    val_dataset = CoffeeDataset(config.VAL_CSV, config.IMAGES_DIR, transform=val_transform)

    # Istanziamo il DataLoader (Lezione 3, Slide 27)
    # shuffle=True è cruciale per il training per rompere le correlazioni
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    print(f"📁 Dati caricati: {len(train_dataset)} training, {len(val_dataset)} validation")

    # 3. SETUP MODELLO, LOSS E OPTIMIZER
    # -------------------------------------------
    model = SimpleCNN(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    
    # Loss Function: BCEWithLogitsLoss per Multi-Label
    # (Concettualmente simile alla CrossEntropy vista in Lezione 3, Slide 24, ma per target binari multipli)
    criterion = nn.BCEWithLogitsLoss()
    
    # Optimizer: Adam (generalmente preferito a SGD puro per convergenza più rapida)
    # Rif: Lezione 3, Slide 30
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # Variabile per tracciare il miglior modello (Checkpointing - Lezione 5, Slide 42)
    best_val_loss = float('inf')

    # 4. TRAINING LOOP (Lezione 3, Slide 38)
    # -------------------------------------------
    for epoch in range(config.EPOCHS):
        # --- FASE DI TRAINING ---
        model.train() # Abilita Dropout e Batch Norm (Lezione 5, Slide 15)
        running_train_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            # Spostiamo i dati sulla GPU/CPU
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
            
            # A. Zero dei gradienti (Lezione 3, Slide 28)
            optimizer.zero_grad()
            
            # B. Forward Pass (Predizione)
            outputs = model(images)
            
            # C. Calcolo Loss
            loss = criterion(outputs, labels)
            
            # D. Backward Pass (Calcolo gradienti)
            loss.backward()
            
            # E. Update dei pesi (Optimizer step)
            optimizer.step()
            
            running_train_loss += loss.item()

        avg_train_loss = running_train_loss / len(train_loader)

        # --- FASE DI VALIDATION ---
        # Rif: Lezione 5, Slide 39
        model.eval() # Disabilita Dropout e blocca Batch Norm
        running_val_loss = 0.0
        
        with torch.no_grad(): # Disabilita il calcolo dei gradienti (risparmia memoria)
            for images, labels in val_loader:
                images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()
        
        avg_val_loss = running_val_loss / len(val_loader)

        # --- LOGGING & CHECKPOINT ---
        print(f"Epoch [{epoch+1}/{config.EPOCHS}] "
              f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Salviamo il modello solo se la loss di validazione migliora (Early Stopping manuale)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"    💾 Miglioramento! Modello salvato in {config.MODEL_SAVE_PATH}")

    print("🏁 Training completato.")

if __name__ == "__main__":
    train_model()