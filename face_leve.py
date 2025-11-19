import cv2
import numpy as np
import os
import requests

# --- 1. CONFIGURAÇÃO GERAL ---
PASTA_DATASET = "meu_dataset"

# LISTA DE EMOÇÕES PERSONALIZADAS
EMOCOES_CUSTOM = ["raiva", "feliz", "triste", "surpresa", "medo", "nojo"]

# Cria automaticamente os dicionários baseados na lista acima
NOME_PARA_ID = {nome: i for i, nome in enumerate(EMOCOES_CUSTOM)}
MAPA_LABELS = {i: nome.capitalize() for i, nome in enumerate(EMOCOES_CUSTOM)}

# --- 2. MODELO GENÉRICO (ONNX) ---
URL_MODELO = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
ARQUIVO_MODELO = "emotion-ferplus-8.onnx"
EMOCOES_ONNX = ['Neutro', 'Felicidade', 'Surpresa', 'Tristeza', 'Raiva', 'Nojo', 'Medo', 'Desprezo']

def baixar_modelo_onnx():
    if not os.path.exists(ARQUIVO_MODELO):
        try:
            r = requests.get(URL_MODELO, allow_redirects=True)
            open(ARQUIVO_MODELO, 'wb').write(r.content)
        except: pass

# --- 3. TREINAMENTO COM MELHORIA DE IMAGEM ---
def treinar_reconhecedor_customizado():
    print("--- Treinando IA Personalizada ---")
    faces = []
    ids = []
    
    if not os.path.exists(PASTA_DATASET):
        print("AVISO: Pasta 'meu_dataset' não existe.")
        return None

    total_fotos = 0

    for emocao_nome, emocao_id in NOME_PARA_ID.items():
        pasta_atual = os.path.join(PASTA_DATASET, emocao_nome)
        
        if not os.path.exists(pasta_atual):
            continue
            
        arquivos = os.listdir(pasta_atual)
        count_local = 0
        for arquivo in arquivos:
            if arquivo.endswith(".jpg") or arquivo.endswith(".png"):
                caminho = os.path.join(pasta_atual, arquivo)
                
                try:
                    # 1. Carrega em Cinza
                    img = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
                    if img is None: continue

                    # 2. Redimensiona
                    img = cv2.resize(img, (100, 100))
                    
                    # 3. TRUQUE: Equalização de Histograma
                    img = cv2.equalizeHist(img)
                    
                    faces.append(img)
                    ids.append(emocao_id)
                    count_local += 1
                except:
                    pass
        
        if count_local > 0:
            print(f"  > {emocao_nome.upper()}: {count_local} fotos carregadas.")
            total_fotos += count_local

    if total_fotos > 0:
        lbph = cv2.face.LBPHFaceRecognizer_create()
        lbph.setRadius(1) 
        lbph.setNeighbors(8)
        lbph.train(faces, np.array(ids))
        print("--- TREINAMENTO CONCLUÍDO! ---")
        return lbph
    else:
        print("Nenhuma foto encontrada nas pastas.")
        return None

# --- INICIALIZAÇÃO ---
baixar_modelo_onnx()
net = cv2.dnn.readNetFromONNX(ARQUIVO_MODELO)
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

reconhecedor_custom = treinar_reconhecedor_customizado()

# Mantive o índice 1 pois você disse que era o que funcionava
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW) 

def analisar_onnx(rosto_img, net):
    try:
        blob = cv2.dnn.blobFromImage(rosto_img, 1.0, (64, 64), (0, 0, 0), swapRB=False, crop=False)
        net.setInput(blob)
        preds = net.forward()[0]
        indice = np.argmax(preds)
        return EMOCOES_ONNX[indice]
    except: return ""

print("\nRodando... (Q para sair)")

while True:
    ret, frame = cap.read()
    if not ret: break

    # --- CORREÇÃO PRINCIPAL AQUI ---
    # Espelha a imagem para ficar igual ao Coletor de Teclado
    frame = cv2.flip(frame, 1) 
    # -------------------------------

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        rosto_gray = gray[y:y+h, x:x+w]
        
        # Resultado Padrão (Genérico)
        resultado_texto = analisar_onnx(rosto_gray, net)
        cor_texto = (0, 255, 0) # Verde

        # Verificação Customizada
        if reconhecedor_custom is not None:
            # Aplica as MESMAS transformações do treino
            rosto_processado = cv2.resize(rosto_gray, (100, 100))
            rosto_processado = cv2.equalizeHist(rosto_processado) 
            
            try:
                id_predito, confianca = reconhecedor_custom.predict(rosto_processado)
                
                # < 70 é uma boa margem. Se quiser ser mais rigoroso, diminua para 60 ou 50.
                if confianca < 70: 
                    nome_custom = MAPA_LABELS.get(id_predito, "Desconhecido")
                    resultado_texto = f"VOCE: {nome_custom}"
                    
                    if nome_custom == "Raiva": cor_texto = (0, 0, 255) 
                    elif nome_custom == "Feliz": cor_texto = (0, 255, 255)
                    elif nome_custom == "Triste": cor_texto = (255, 0, 0)
                    else: cor_texto = (255, 100, 0)
                    
                    resultado_texto += f" ({int(confianca)})"
            except: pass

        cv2.putText(frame, resultado_texto, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor_texto, 2)

    cv2.imshow('Detector Avancado', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()