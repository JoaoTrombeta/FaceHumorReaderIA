import cv2
import numpy as np
import os
import requests

# --- CONFIGURAÇÃO DO MODELO DE EMOÇÃO ---
# Vamos usar um modelo ONNX leve (FER+) que roda direto no OpenCV
URL_MODELO = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
ARQUIVO_MODELO = "emotion-ferplus-8.onnx"
EMOCOES = ['Neutro', 'Felicidade', 'Surpresa', 'Tristeza', 'Raiva', 'Nojo', 'Medo', 'Desprezo']

def baixar_modelo():
    if not os.path.exists(ARQUIVO_MODELO):
        print("Baixando o modelo de IA (apenas na 1ª vez)... aguarde...")
        try:
            r = requests.get(URL_MODELO, allow_redirects=True)
            open(ARQUIVO_MODELO, 'wb').write(r.content)
            print("Download concluído!")
        except Exception as e:
            print(f"Erro ao baixar: {e}")
            exit()

# 1. Verifica e carrega o modelo
baixar_modelo()
net = cv2.dnn.readNetFromONNX(ARQUIVO_MODELO)

# 2. Carrega o detector de rostos (leve)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 3. Inicia a webcam
cap = cv2.VideoCapture(0)

# Função auxiliar para processar a emoção
def analisar_emocao(rosto_img, net):
    try:
        # Prepara a imagem para o formato que a IA entende (64x64, escala de cinza)
        blob = cv2.dnn.blobFromImage(rosto_img, 1.0, (64, 64), (0, 0, 0), swapRB=False, crop=False)
        net.setInput(blob)
        preds = net.forward()[0] # Pega as probabilidades
        
        # Aplica softmax simples para normalizar (opcional, mas ajuda na lógica)
        preds = np.exp(preds) / np.sum(np.exp(preds))
        
        # Pega o índice da maior probabilidade
        indice = np.argmax(preds)
        return EMOCOES[indice], preds[indice]
    except:
        return "Erro", 0

print("Iniciando Detector de Emoções Leve...")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Converte para cinza (necessário para detecção e para o modelo de emoção)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detecta rostos
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Desenha o quadrado
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Recorta APENAS a área do rosto para enviar para a IA
        rosto_recorte = gray[y:y+h, x:x+w]
        
        # Analisa a emoção desse recorte
        humor, confianca = analisar_emocao(rosto_recorte, net)

        # Escreve na tela
        texto = f"{humor}"
        cv2.putText(frame, texto, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Detector de Emoções (Sem TensorFlow)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()