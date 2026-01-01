import cv2

def preview_camera():
    # -----------------------------------------------------
    # CONFIGURAZIONE
    # Prova 1 per RealSense. Se non va, prova 0 o 2.
    CAMERA_ID = 0 
    # -----------------------------------------------------

    cap = cv2.VideoCapture(CAMERA_ID)

    # Fallback automatico se l'ID 1 non va
    if not cap.isOpened():
        print(f"⚠️ Camera {CAMERA_ID} non trovata. Provo Camera 0...")
        CAMERA_ID = 0
        cap = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        print("❌ ERRORE: Nessuna camera rilevata.")
        return

    print(f"\n🎥 AVVIO LIVE PREVIEW (Camera ID: {CAMERA_ID})")
    print("---------------------------------------------")
    print("✅ Obiettivo: Centra la macchinetta.")
    print("❌ Non sto salvando nulla.")
    print("👉 Premi 'q' sulla tastiera per chiudere.")
    print("---------------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Errore lettura frame.")
            break

        # Disegna una croce verde al centro per aiutarti a puntare
        height, width = frame.shape[:2]
        center_x = width // 2
        center_y = height // 2
        
        # Linea Verticale
        cv2.line(frame, (center_x, 0), (center_x, height), (0, 255, 0), 1)
        # Linea Orizzontale
        cv2.line(frame, (0, center_y), (width, center_y), (0, 255, 0), 1)

        # Mostra il video
        cv2.imshow('SETUP POSIZIONE - Premi Q per uscire', frame)

        # Esci con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    preview_camera()