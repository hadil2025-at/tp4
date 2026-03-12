import cv2
import numpy as np
import os


class FaceRecognitionPCA:
    def __init__(self, k):
        # nombre de composantes principales
        self.k = k
        # détecteur Viola-Jones
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.mean_face = None
        self.eigenfaces = None
        self.training_projections = []
        self.labels = []

    # ------------------------------
    # Détection du visage
    # ------------------------------
    def detect_face(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (100, 100))
            return face, (x, y, w, h)
       
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (100, 100))
        return face, None

    # ------------------------------
    # Charger les images d'entrainement
    # ------------------------------
    def prepare_training_set(self, folder_path):
        X = []
        for file in sorted(os.listdir(folder_path)):
            if not file.lower().endswith((".jpg", ".jpeg", ".png", ".pgm", ".bmp")):
                continue
            path = os.path.join(folder_path, file)
            img = cv2.imread(path)
            if img is None:
                continue
            face, _ = self.detect_face(img)
            if face is not None:
                X.append(face.flatten().astype(np.float64))
                self.labels.append(os.path.splitext(file)[0])  # nom sans extension
                print(f"  Chargé : {file} → label = {os.path.splitext(file)[0]}")
        self.X = np.array(X)
        print(f"[Dataset] {len(X)} visages chargés.")

    # ------------------------------
    # Calcul PCA (Eigenfaces)
    # ------------------------------
    def compute_pca(self):
        # moyenne
        self.mean_face = np.mean(self.X, axis=0)
        # centrage
        A = self.X - self.mean_face
        # matrice de covariance compacte (N x N)
        C = np.dot(A, A.T) / len(A)
        # vecteurs propres
        eigenvalues, eigenvectors_compact = np.linalg.eigh(C)
        # trier décroissant
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors_compact = eigenvectors_compact[:, idx]
        # reprojeter dans l'espace original
        eigenvectors_full = np.dot(A.T, eigenvectors_compact)
        # normaliser
        for i in range(eigenvectors_full.shape[1]):
            norm = np.linalg.norm(eigenvectors_full[:, i])
            if norm > 0:
                eigenvectors_full[:, i] /= norm
        # garder k composantes
        k = min(self.k, len(self.X) - 1)
        self.eigenfaces = eigenvectors_full[:, :k]
        # projections training
        for face in A:
            proj = np.dot(face, self.eigenfaces)
            self.training_projections.append(proj)
        print(f"[PCA] k={k} composantes calculées.")

    # ------------------------------
    # Projection d'un visage
    # ------------------------------
    def project(self, face_vector):
        face_centered = face_vector.astype(np.float64) - self.mean_face
        projection = np.dot(face_centered, self.eigenfaces)
        return projection

    # ------------------------------
    # Reconnaissance
    # ------------------------------
    def recognize(self, image_path, threshold):
        img = cv2.imread(image_path)
        if img is None:
            print(f"Image introuvable : {image_path}")
            return
        face, rect = self.detect_face(img)
        if face is None:
            print("Aucun visage détecté.")
            return

        face_vector = face.flatten()
        test_proj = self.project(face_vector)

        min_dist = float("inf")
        identity = None
        for i, train_proj in enumerate(self.training_projections):
            dist = np.linalg.norm(test_proj - train_proj)
            if dist < min_dist:
                min_dist = dist
                identity = self.labels[i]

        decision = "Match" if min_dist < threshold else "No Match"
        return identity, min_dist, decision, rect, img


# ------------------------------
# Programme principal
# ------------------------------
def main():
    k = 2           
    threshold = 3000

    model = FaceRecognitionPCA(k)

    # Charger les images d'entrainement
    model.prepare_training_set("images")

    # Construire la PCA
    model.compute_pca()

    # Image test (on teste avec personne1)
    test_image = "images/personne1.jpg"
    print(f"\n[Test] Image : {test_image}")

    result = model.recognize(test_image, threshold)
    if result is None:
        return

    identity, dist, decision, rect, img = result

    # Affichage résultats
    print("\n--- Résultats ---")
    print(f"  Distance minimale : {dist:.2f}")
    print(f"  Identité prédite  : {identity}")
    print(f"  Décision          : {decision}")

    # Annotation de l'image
    color = (0, 255, 0) if decision == "Match" else (0, 0, 255)
    if rect is not None:
        x, y, w, h = rect
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img, f"{identity}", (x, y-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(img, f"d={dist:.0f}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, decision, (x, y+h+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Résultat - Reconnaissance faciale", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()