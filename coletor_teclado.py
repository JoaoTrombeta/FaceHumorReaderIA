import cv2
import os
import time
import requests
import numpy as np # Necessário para criar a barra lateral

# --- 1. CONFIGURAÇÃO ---
PASTA_DATASET = "meu_dataset"

# Lista de Emoções e suas cores
# Formato: "chave": ("Nome", (B, G, R))
INFO_EMOCOES = {
    "raiva":    {"nome": "RAIVA",    "cor": (0, 0, 255),     "tecla": 'R'},
    "feliz":    {"nome": "FELIZ",    "cor": (0, 255, 255),   "tecla": 'F'},
    "triste":   {"nome": "TRISTE",   "cor": (255, 0, 0),     "tecla": 'T'},
    "surpresa": {"nome": "SURPRESA", "cor": (255, 255, 0),   "tecla": 'S'},
    "medo":     {"nome": "MEDO",     "cor": (255, 0, 255),   "tecla": 'M'},
    "nojo":     {"nome": "NOJO",     "cor": (0, 255, 0),     "tecla": 'N'}
}

# Cria pastas
for emocao in INFO_EMOCOES.keys():
    caminho = os.path.join(PASTA_DATASET, emocao)
    if not os.path.exists(caminho):
        os.makedirs(caminho)

# --- 2. CORREÇÃO XML ---
ARQUIVO_FACE = 'haarcascade_frontalface_default.xml'
if not os.path.exists(ARQUIVO_FACE):
    url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
    r = requests.get(url)
    with open(ARQUIVO_FACE, 'wb') as f:
        f.write(r.content)

face_cascade = cv2.CascadeClassifier(ARQUIVO_FACE)

# --- 3. INICIALIZAÇÃO ---
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
emocao_atual = "raiva"
mensagem_feedback = ""
tempo_feedback = 0

print("--- COLETOR COM MENU LATERAL ---")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # 1. Prepara a imagem da câmera
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
    
    height, width, _ = frame.shape

    # 2. CRIA A BARRA LATERAL (SIDEBAR)
    # Largura de 220 pixels, altura igual a da câmera
    largura_menu = 220
    sidebar = np.zeros((height, largura_menu, 3), dtype=np.uint8)
    
    # Cabeçalho do Menu
    cv2.putText(sidebar, "CONTROLE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    cv2.line(sidebar, (0, 40), (largura_menu, 40), (100, 100, 100), 1)

    # 3. DESENHA A LISTA DE EMOÇÕES NA BARRA LATERAL
    y_pos = 80
    
    for chave, info in INFO_EMOCOES.items():
        nome = info["nome"]
        cor = info["cor"]
        tecla = info["tecla"]
        
        # Se for a emoção selecionada, destaca ela
        if chave == emocao_atual:
            # Desenha um retângulo de fundo para destacar
            cv2.rectangle(sidebar, (0, y_pos - 25), (largura_menu, y_pos + 10), (50, 50, 50), -1)
            # Desenha uma "setinha" ou barra colorida no canto
            cv2.rectangle(sidebar, (0, y_pos - 25), (5, y_pos + 10), cor, -1)
            
            texto_menu = f"[{tecla}] {nome}"
            cv2.putText(sidebar, texto_menu, (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
        else:
            # Item não selecionado (fica cinza)
            texto_menu = f"[{tecla}] {nome}"
            cv2.putText(sidebar, texto_menu, (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
            
        y_pos += 50 # Pula linha

    # 4. INSTRUÇÕES NO RODAPÉ DA BARRA
    cv2.line(sidebar, (0, height - 100), (largura_menu, height - 100), (100, 100, 100), 1)
    cv2.putText(sidebar, "Pressione", (10, height - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(sidebar, "ESPACO", (10, height - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(sidebar, "para salvar", (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # 5. DESENHA NA CÂMERA (Quadrados no rosto)
    cor_atual = INFO_EMOCOES[emocao_atual]["cor"]
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), cor_atual, 2)
        
        # Se for Nojo, mostra aviso na tela da câmera também
        if emocao_atual == "nojo":
            cv2.putText(frame, "LINGUA!", (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Feedback visual de "FOTO SALVA" na tela da câmera
    if time.time() - tempo_feedback < 1.0:
        cv2.putText(frame, mensagem_feedback, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    # 6. JUNTA AS DUAS IMAGENS (Menu + Camera)
    # hstack = Horizontal Stack (Empilhar lado a lado)
    layout_final = np.hstack([sidebar, frame])

    cv2.imshow('Coletor Dashboard', layout_final)

    # --- CONTROLES ---
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord('q'): break
    elif tecla == ord('r'): emocao_atual = "raiva"
    elif tecla == ord('f'): emocao_atual = "feliz"
    elif tecla == ord('t'): emocao_atual = "triste"
    elif tecla == ord('s'): emocao_atual = "surpresa"
    elif tecla == ord('m'): emocao_atual = "medo"
    elif tecla == ord('n'): emocao_atual = "nojo"
    
    elif tecla == 32: # Espaço
        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            rosto_recorte = frame[y:y+h, x:x+w]
            timestamp = int(time.time() * 1000)
            nome_arquivo = f"{PASTA_DATASET}/{emocao_atual}/img_{timestamp}.jpg"
            cv2.imwrite(nome_arquivo, rosto_recorte)
            print(f"Salvo: {nome_arquivo}")
            mensagem_feedback = "SALVO!"
            tempo_feedback = time.time()
        else:
            mensagem_feedback = "SEM ROSTO"
            tempo_feedback = time.time()

cap.release()
cv2.destroyAllWindows()