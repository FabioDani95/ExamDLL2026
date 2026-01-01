"""
ARCHITETTURA RETE NEURALE (CNN)
Definisce la struttura della rete (Layer Convoluzionali, Pooling, Linear).
Il metodo `forward` stabilisce come i dati attraversano la rete.
NOTA: L'output finale sono "logits" grezzi (nessuna Sigmoide qui), per stabilità numerica con la Loss.
"""
"""
ARCHITETTURA RETE NEURALE (CNN)
Definisce la struttura della rete seguendo lo schema Conv -> ReLU -> Pool
descritto nella Lezione 5 (slide 32 e 50).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=5):
        """
        Definizione dei componenti della rete.
        La classe deve estendere nn.Module (Lezione 3, Slide 32).
        """
        super(SimpleCNN, self).__init__()
        
        # --- BLOCCO ESTRAZIONE FEATURES (Convolutional Part) ---
        
        # Blocco 1
        # Conv2d: Input 3 canali (RGB), Output 32 filtri, Kernel 3x3. out_channels sono le feature maps.
        # Rif: Lezione 5, Slide 34 e 39
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32) # Opzionale: Batch Normalization (Lezione 5, Slide 13)
        
        # Blocco 2
        # Input 32 (dal layer precedente), Output 64
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Blocco 3
        # Input 64, Output 128
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Pooling Layer
        # MaxPool riduce la dimensione spaziale (H x W) a metà
        # Rif: Lezione 5, Slide 45 e 47
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- BLOCCO CLASSIFICAZIONE (Fully Connected Part) ---
        
        # Calcolo dimensione appiattita (Flatten size):
        # Immagine input: 224x224
        # Dopo Pool 1: 112x112
        # Dopo Pool 2: 56x56
        # Dopo Pool 3: 28x28
        # Canali finali: 128
        # Totale neuroni: 128 * 28 * 28
        self.flatten_size = 128 * 28 * 28
        
        # Layer Lineare (Fully Connected)
        # Rif: Lezione 3, Slide 26
        self.fc1 = nn.Linear(self.flatten_size, 512)
        self.dropout = nn.Dropout(0.5) # Regolarizzazione (Lezione 5, Slide 11)
        self.fc2 = nn.Linear(512, num_classes) # Output finale (5 classi)

    def forward(self, x):
        """
        Definisce il flusso dei dati (Forward Pass).
        Rif: Lezione 5, Slide 50 ("Put everything together")
        """
        # Blocco 1: Conv -> Batch Norm -> ReLU -> Pool
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)      # Attivazione (Lezione 2, Slide 13)
        x = self.pool(x)   # Downsampling

        # Blocco 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # Blocco 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # Appiattimento (Flattening)
        # Trasforma il tensore 3D (C,H,W) in un vettore 1D per i layer lineari
        # Rif: Lezione 5, Slide 33
        x = x.view(-1, self.flatten_size) 

        # Classificatore
        x = F.relu(self.fc1(x))
        x = self.dropout(x) # Spegne neuroni casuali in training (Lezione 5, Slide 12)
        x = self.fc2(x)
        
        # IMPORTANTE: 
        # Ritorniamo i "logits" grezzi, non applichiamo Sigmoid o Softmax qui.
        # Come detto nella Lezione 3 (slide 34) per la CrossEntropy, anche la 
        # BCEWithLogitsLoss che useremo include l'attivazione internamente.
        return x