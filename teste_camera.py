import cv2

def testar_cameras():
    # Testa as primeiras 5 possibilidades (0, 1, 2, 3, 4)
    for i in range(5):
        print(f"Testando câmera índice {i}...", end=" ")
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) # CAP_DSHOW ajuda no Windows
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"✅ FUNCIONANDO! (Resolução: {frame.shape[1]}x{frame.shape[0]})")
            else:
                print("⚠️ Abre, mas dá tela preta (pode estar em uso ou travada).")
            cap.release()
        else:
            print("❌ Nenhuma câmera encontrada.")

testar_cameras()