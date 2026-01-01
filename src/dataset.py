"""
GESTIONE DATI (Custom Dataset)
Definisce la classe `CoffeeDataset` che eredita da torch.utils.data.Dataset.
Il suo compito è leggere il file CSV, trovare l'immagine corrispondente su disco,
convertirla in Tensore e restituire la coppia (Immagine, Etichette) al DataLoader.
"""

"""
GESTIONE DATI (Custom Dataset)
Basato su PyTorch Dataset class come visto nella Lezione 3.
Legge il CSV, apre le immagini e restituisce coppie (immagine, etichette).
"""

import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset #Dataset è una classe astratta (come un "template" o "contratto"). Stai importando questa classe per poterla ereditare (estendere) e creare il tuo dataset personalizzato.
# Perché è importante? In DL,devi dire alla rete neurale dove trovare i tuoi dati (immagini, testo, numeri...). Dataset è il modo standard di PyTorch per organizzare questi dati.


class CoffeeDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None): #metodo costruttore che mi permette di inizializzare l'oggetto con i parametri passati. 
        """
        Argomenti:
            csv_file (string): Percorso al file CSV con le annotazioni.
            root_dir (string): Directory con tutte le immagini.
            transform (callable, optional): Trasformazioni opzionali da applicare (es. ToTensor).
        Rif: Lezione 3, Slide 25 
        """
        self.annotations = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        """
        Restituisce la lunghezza totale del dataset.
        Rif: Lezione 3, Slide 25 
        """
        return len(self.annotations)

    def __getitem__(self, index):
        """
        Carica e restituisce l'immagine e le etichette all'indice specificato.
        Rif: Lezione 3, Slide 25 
        """
        # 1. Recupera il nome dell'immagine dalla riga 'index' del CSV (colonna 0)
        img_name = os.path.join(self.root_dir, self.annotations.iloc[index, 0])
        
        # 2. Apre l'immagine. 
        # Come visto nella Lezione 5, usiamo PIL per aprire e convertire in RGB
        image = Image.open(img_name).convert('RGB') # [cite: 2205]

        # 3. Recupera le etichette (Target)
        # Le colonne dalla 1 alla 6 contengono i tuoi 0 e 1 (PlasticBody, Lever, etc.)
        # Li convertiamo in FloatTensor perché serve per la Loss Function (BCEWithLogitsLoss)
        labels = torch.tensor(self.annotations.iloc[index, 1:].values.astype('float32'))

        # 4. Applica le trasformazioni (es. Resize, ToTensor) se definite
        if self.transform:
            image = self.transform(image)

        return image, labels