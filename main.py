import cv2
import numpy as np

# Charge notre détecteur YOLO entraîné sur l'ensemble de données COCO (80 classes)
net = cv2.dnn.readNetFromDarknet('yolov4.cfg', 'yolov4.weights')
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
ln = net.getLayerNames()
ln = [ln[i - 1] for i in net.getUnconnectedOutLayers()]

DEFAULT_CONFIANCE = 0.5
THRESHOLD = 0.4
# Charge les étiquettes de classes COCO sur lesquelles le modèle YOLO a été entraîné
with open('coco.names', 'r') as f:
    LABELS = f.read().splitlines()

# Initialise le flux vidéo, pointeur vers le fichier vidéo de sortie
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la webcam")
    exit()

while True:
    ret, image = cap.read()
    if not ret or image is None:
        print("Erreur: Impossible de lire l'image de la webcam")
        break
    height, width, _ = image.shape

    blob = cv2.dnn.blobFromImage(image, 1/255, (416, 416), (0,0,0), swapRB=True, crop=False)
    net.setInput(blob)
    layerOutputs = net.forward(ln)

    # Initialise nos listes de boîtes de délimitation détectées, confiances et ID de classe, respectivement
    boxes = []
    confidences = []
    classIDs = []

    # Boucle sur chaque sortie de couche
    for output in layerOutputs:
        # Boucle sur chacune des détections
        for detection in output:
            # Extrait l'ID de classe et la confiance (c.-à-d., probabilité)
            # de la détection d'objet actuelle
            scores = detection[5:]
            classID = np.argmax(scores)
            confidence = scores[classID]
            # Filtre les faibles prédictions en s'assurant que la détection
            # de probabilité est supérieure à la probabilité minimale
            if confidence > DEFAULT_CONFIANCE:
                # Redimensionne les coordonnées de la boîte de délimitation par rapport à
                # la taille de l'image, en gardant à l'esprit que YOLO
                # retourne réellement les coordonnées du centre (x, y) de
                # la boîte de délimitation suivie par la largeur et la hauteur
                # des boîtes
                box = detection[0:4] * np.array([width, height, width, height])
                (centerX, centerY, W, H) = box.astype("int")
                # Utilise les coordonnées du centre (x, y) pour dériver le coin supérieur
                # et le coin gauche de la boîte de délimitation
                x = int(centerX - (W / 2))
                y = int(centerY - (H / 2))
                # Met à jour notre liste de coordonnées de boîte de délimitation,
                # confiances et ID de classe
                boxes.append([x, y, int(W), int(H)])
                confidences.append(float(confidence))
                classIDs.append(classID)
        
    # Applique la suppression non-maximale pour supprimer les boîtes
    # de délimitation faible et chevauchante
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, DEFAULT_CONFIANCE, THRESHOLD)

    # Initialise une liste de couleurs pour représenter chaque étiquette de classe possible
    COLORS = np.random.uniform(0, 255, size=(len(LABELS), 3))

    # S'assure qu'au moins une détection existe
    if len(indexes) > 0:
        # Boucle sur les indexes que nous gardons
        for i in indexes.flatten():
            # Extrait les coordonnées de la boîte de délimitation
            (x, y, w, h) = boxes[i]
            # Dessine un rectangle de boîte de délimitation et une étiquette sur le cadre
            color = COLORS[classIDs[i]]
            text = "{}: {:.4f}".format(LABELS[classIDs[i]], confidences[i])
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(image, text, (x, y + 20 ), cv2.FONT_HERSHEY_PLAIN, 2, color, 2)

    cv2.imshow('Image', image)
    if cv2.waitKey(1)==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()