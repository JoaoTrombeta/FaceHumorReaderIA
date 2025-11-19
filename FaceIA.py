import cv2
from deepface import DeepFace

# 1. Abre a conexão com a webcam (o número 0 é a câmera padrão)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro: Não foi possível acessar a câmera.")
    exit()

print("Iniciando... (A primeira vez pode demorar pois vai baixar os modelos)")

while True:
    # 2. Lê um quadro (frame) da câmera
    ret, frame = cap.read()
    if not ret:
        print("Erro ao capturar imagem.")
        break

    try:
        # 3. DeepFace analisa o frame
        # enforce_detection=False permite que o código continue rodando mesmo se não achar rosto
        resultado = DeepFace.analyze(frame, actions=['age', 'emotion'], enforce_detection=False)
        
        # Pega o primeiro rosto detectado (o resultado é uma lista)
        dados = resultado[0]
        
        # Extrai a região do rosto para desenhar o quadrado
        region = dados['region']
        x, y, w, h = region['x'], region['y'], region['w'], region['h']
        
        # Extrai idade e emoção
        idade = dados['age']
        humor = dados['dominant_emotion']
        
        # Tradução simples dos humores (opcional)
        traducoes = {
            'angry': 'Bravo', 'disgust': 'Nojo', 'fear': 'Medo', 
            'happy': 'Feliz', 'sad': 'Triste', 'surprise': 'Surpresa', 
            'neutral': 'Neutro'
        }
        humor_traduzido = traducoes.get(humor, humor)

        # 4. Desenha na tela
        # Retângulo verde no rosto
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Texto com idade e humor
        texto = f"{humor_traduzido}, {idade} anos"
        cv2.putText(frame, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    except Exception as e:
        # Se der erro na detecção, apenas ignora e continua o vídeo
        pass

    # 5. Mostra a janela
    cv2.imshow('Detector de Idade e Humor (Pressione Q para sair)', frame)

    # Se apertar a tecla 'q', fecha o programa
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Limpeza final
cap.release()
cv2.destroyAllWindows()