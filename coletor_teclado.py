import cv2
import os
import time
import requests

# --- 1. PREPARAÇÃO DE PASTAS ---
PASTA_DATASET = "meu_dataset"
# Cria pastas para Raiva e Feliz automaticamente
for emocao in ["raiva", "feliz"]:
    caminho = os.path.join(PASTA_DATASET, emocao)
    if not os.path.exists(caminho):
        os.makedirs(caminho)

# --- 2. CORREÇÃO AUTOMÁTICA DO XML (BUG DO JOÃO) ---
ARQUIVO_FACE = 'haarcascade_frontalface_default.xml'
if not os.path.exists(ARQUIVO_FACE):
    print("Baixando XML...")
    url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
    r = requests.get(url)
    with open(ARQUIVO_FACE, 'wb') as f:
        f.write(r.content)

face_cascade = cv2.CascadeClassifier(ARQUIVO_FACE)

# --- 3. INICIALIZAÇÃO ---
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW) # CAP_DSHOW para windows

emocao_atual = "raiva" # Começa gravando raiva
cor_status = (0, 0, 255) # Vermelho para raiva
mensagem_feedback = ""
tempo_feedback = 0

print("--- COLETOR INICIADO ---")
print("TECLA 'r': Mudar para RAIVA")
print("TECLA 'f': Mudar para FELIZ")
print("BARRA DE ESPAÇO: SALVAR FOTO")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Espelha e converte
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))

    # --- DESENHO E INTERFACE ---
    # Mostra qual emoção estamos gravando agora
    cv2.putText(frame, f"MODO ATUAL: {emocao_atual.upper()}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, cor_status, 2)
    cv2.putText(frame, "[ESPACO] para salvar", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Desenha quadrado no rosto
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), cor_status, 2)

    # Mostra feedback "SALVO!" se tiver tirado foto recentemente
    if time.time() - tempo_feedback < 1.0:
        cv2.putText(frame, mensagem_feedback, (x, y-10) if len(faces) else (20, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.imshow('Coletor via Teclado', frame)

    # --- CONTROLE DO TECLADO ---
    tecla = cv2.waitKey(1) & 0xFF

    if tecla == ord('q'): 
        break
    
    elif tecla == ord('r'):
        emocao_atual = "raiva"
        cor_status = (0, 0, 255) # Vermelho
    
    elif tecla == ord('f'):
        emocao_atual = "feliz"
        cor_status = (0, 255, 255) # Amarelo/Ciano

    elif tecla == 32: # 32 é o código da BARRA DE ESPAÇO
        if len(faces) > 0:
            # Pega o primeiro rosto detectado
            (x, y, w, h) = faces[0]
            rosto_recorte = frame[y:y+h, x:x+w]
            
            # Salva o arquivo com timestamp para não repetir nomes
            timestamp = int(time.time() * 1000)
            nome_arquivo = f"{PASTA_DATASET}/{emocao_atual}/img_{timestamp}.jpg"
            
            cv2.imwrite(nome_arquivo, rosto_recorte)
            print(f"Salvo em: {nome_arquivo}")
            
            mensagem_feedback = "SALVO!"
            tempo_feedback = time.time()
        else:
            mensagem_feedback = "ERRO: SEM ROSTO"
            tempo_feedback = time.time()

cap.release()
cv2.destroyAllWindows()