import numpy as np


class LinearClassifier:
    def __init__(self, input_dim: int, num_classes: int):
        # Inizializzazione pesi piccoli random
        self.W = 0.0001 * np.random.randn(input_dim, num_classes)
        self.b = np.zeros((1, num_classes))

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Input: X di dimensione (N, D) -> N immagini appiattite
        Output: Scores di dimensione (N, K)
        Formula: Y = X * W + b
        """
        # Prodotto Matriciale (Dot Product)
        scores = np.dot(X, self.W) + self.b
        return scores


if __name__ == "__main__":
    # 1. Creiamo dei dati finti (es. 5 immagini, ognuna con 4 pixel)
    # N=5, D=4
    N, D = 5, 4
    K = 3  # Supponiamo 3 classi (es. Gatto, Cane, Nave)

    X_dummy = np.random.randn(N, D)
    print(f"Input Shape (N, D): {X_dummy.shape}")

    # 2. Istanziamo il classificatore
    model = LinearClassifier(input_dim=D, num_classes=K)
    print(f"Weights Shape (D, K): {model.W.shape}")
    print(f"Bias Shape (1, K):    {model.b.shape}")

    # 3. Facciamo il Forward Pass (Predizione)
    scores = model.forward(X_dummy)

    print("\n--- OUTPUT SCORES (Forward Pass) ---")
    print(f"Output Shape (N, K): {scores.shape}")
    print("Scores grezzi (logits) per i 5 esempi:")
    print(scores)
