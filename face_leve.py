import cv2
import numpy as np
import os
import requests

# --- 1. CONFIGURAÇÃO GERAL ---
PASTA_DATASET = "meu_dataset"
EMOCOES_CUSTOM = ["raiva", "feliz", "triste", "surpresa", "medo", "nojo"]

# Cores iguais ao coletor
CORES_EMOCAO = {
    "Raiva": (0, 0, 255), "Feliz": (0, 255, 255), "Triste": (255, 0, 0),
    "Surpresa": (255, 255, 0), "Medo": (255, 0, 255), "Nojo": (0, 255, 0)
}

NOME_PARA_ID = {nome: i for i, nome in enumerate(EMOCOES_CUSTOM)}
MAPA_LABELS = {i: nome.capitalize() for i, nome in enumerate(EMOCOES_CUSTOM)}

# --- 2. DOWNLOAD DOS MODELOS ---
ARQUIVOS = {
    "emotion_onnx": {
        "url": "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        "nome": "emotion-ferplus-8.onnx"
    },
    "face_proto": {
        "url": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        "nome": "deploy.prototxt"
    },
    "face_model": {
        "url": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
        "nome": "res10_300x300_ssd_iter_140000.caffemodel"
    }
}

def baixar_arquivos():
    for chave, dados in ARQUIVOS.items():
        if not os.path.exists(dados["nome"]):
            print(f"Baixando {dados['nome']}...")
            try:
                r = requests.get(dados["url"], allow_redirects=True)
                open(dados["nome"], 'wb').write(r.content)
            except: pass

# --- 3. TREINAMENTO (LBPH) ---
def treinar_reconhecedor_customizado():
    print("--- Treinando IA Personalizada ---")
    faces = []
    ids = []
    
    if not os.path.exists(PASTA_DATASET):
        print("Dataset vazio.")
        return None

    total_fotos = 0
    for emocao_nome, emocao_id in NOME_PARA_ID.items():
        pasta_atual = os.path.join(PASTA_DATASET, emocao_nome)
        if not os.path.exists(pasta_atual): continue
            
        arquivos = os.listdir(pasta_atual)
        for arquivo in arquivos:
            if arquivo.endswith(".jpg") or arquivo.endswith(".png"):
                caminho = os.path.join(pasta_atual, arquivo)
                try:
                    img = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
                    if img is None: continue
                    img = cv2.resize(img, (100, 100))
                    img = cv2.equalizeHist(img)
                    faces.append(img)
                    ids.append(emocao_id)
                    total_fotos += 1
                except: pass
    
    if total_fotos > 0:
        lbph = cv2.face.LBPHFaceRecognizer_create()
        lbph.setRadius(1); lbph.setNeighbors(8)
        lbph.train(faces, np.array(ids))
        print(f"Treinado com {total_fotos} fotos.")
        return lbph
    return None

# --- INICIALIZAÇÃO ---
baixar_arquivos()

# Carrega Modelos
net_emocao = cv2.dnn.readNetFromONNX(ARQUIVOS["emotion_onnx"]["nome"])
EMOCOES_ONNX = ['Neutro', 'Felicidade', 'Surpresa', 'Tristeza', 'Raiva', 'Nojo', 'Medo', 'Desprezo']
net_face = cv2.dnn.readNetFromCaffe(ARQUIVOS["face_proto"]["nome"], ARQUIVOS["face_model"]["nome"])

reconhecedor_custom = treinar_reconhecedor_customizado()
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW) 

print("\nRodando Detector DNN (Corrigido para Escala de Cinza)...")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    (h, w) = frame.shape[:2]

    # Detecção Facial DNN
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net_face.setInput(blob)
    deteccoes = net_face.forward()

    for i in range(0, deteccoes.shape[2]):
        confianca = deteccoes[0, 0, i, 2]

        if confianca > 0.5:
            box = deteccoes[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w, endX), min(h, endY)

            if (endX - startX) < 20 or (endY - startY) < 20: continue

            cv2.rectangle(frame, (startX, startY), (endX, endY), (100, 100, 100), 2)

            try:
                # --- CORREÇÃO DO ERRO AQUI ---
                # 1. Recorta o rosto COLORIDO (para visualização se precisasse)
                rosto_colorido = frame[startY:endY, startX:endX]
                
                # 2. Converte para CINZA (Obrigatório para as IAs de Emoção)
                rosto_gray = cv2.cvtColor(rosto_colorido, cv2.COLOR_BGR2GRAY)
                
                # --- ANÁLISE GENÉRICA (ONNX) ---
                # AGORA USAMOS 'rosto_gray' E NÃO 'frame'
                blob_emo = cv2.dnn.blobFromImage(rosto_gray, 1.0, (64, 64), (0, 0, 0), swapRB=False, crop=False)
                net_emocao.setInput(blob_emo)
                preds = net_emocao.forward()[0]
                resultado_texto = EMOCOES_ONNX[np.argmax(preds)]
                cor_texto = (100, 255, 100)

                # --- ANÁLISE PERSONALIZADA (LBPH) ---
                if reconhecedor_custom is not None:
                    rosto_proc = cv2.resize(rosto_gray, (100, 100))
                    rosto_proc = cv2.equalizeHist(rosto_proc)
                    id_predito, confianca_lbph = reconhecedor_custom.predict(rosto_proc)

                    if confianca_lbph < 75:
                        nome_custom = MAPA_LABELS.get(id_predito, "Desconhecido")
                        cor_texto = CORES_EMOCAO.get(nome_custom, (255, 255, 255))
                        resultado_texto = f"VOCE: {nome_custom}"

                y_text = startY - 10 if startY - 10 > 10 else startY + 10
                cv2.putText(frame, resultado_texto, (startX, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor_texto, 2)
            except Exception as e: 
                # print(e) # Descomente se quiser ver o erro no terminal
                pass

    cv2.imshow('Detector Final', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()