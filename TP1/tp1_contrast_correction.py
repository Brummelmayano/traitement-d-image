import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Constantes
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = BASE_DIR
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURE_SIZE = (15, 10)

def load_image(image_path):
    """
    Charger l'image en niveaux de gris.
    """
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Impossible de charger l'image : {image_path}")
    return image

def calculate_histogram(image):
    """
    Calculer l'histogramme de l'image.
    """
    hist = cv2.calcHist([image], [0], None, [256], [0, 256])
    return hist.flatten()

def histogram_equalization(image):
    """
    Appliquer l'égalisation d'histogramme.
    """
    return cv2.equalizeHist(image)

def linear_transformation(image, alpha, beta):
    """
    Appliquer une transformation linéaire : new_pixel = alpha * pixel + beta
    """
    result = alpha * image.astype(np.float32) + beta
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

def gamma_correction(image, gamma):
    """
    Appliquer une correction gamma.
    """
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(image, table)

def visualize_results(original, processed, method_name, params_str):
    """
    Créer une figure avec visualisation de l'image originale, traitée et leurs histogrammes.
    """
    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE)
    fig.suptitle(f'Correction de Contraste - {method_name}', fontsize=16)

    # Image originale
    axes[0, 0].imshow(original, cmap='gray')
    axes[0, 0].set_title('Image Originale')
    axes[0, 0].axis('off')

    # Histogramme original
    hist_orig = calculate_histogram(original)
    axes[0, 1].plot(hist_orig, color='black')
    axes[0, 1].set_title('Histogramme Original')
    axes[0, 1].set_xlabel('Valeur de Pixel')
    axes[0, 1].set_ylabel('Fréquence')
    axes[0, 1].grid(True)

    # Image traitée
    axes[1, 0].imshow(processed, cmap='gray')
    axes[1, 0].set_title(f'Image Traité - {params_str}')
    axes[1, 0].axis('off')

    # Histogramme traité
    hist_proc = calculate_histogram(processed)
    axes[1, 1].plot(hist_proc, color='black')
    axes[1, 1].set_title('Histogramme Traité')
    axes[1, 1].set_xlabel('Valeur de Pixel')
    axes[1, 1].set_ylabel('Fréquence')
    axes[1, 1].grid(True)

    plt.tight_layout()
    return fig

def save_result(figure, processed_image, image_name, method_folder, params_str):
    """
    Sauvegarder la figure et l'image traitée.
    """
    base_name = os.path.splitext(image_name)[0]
    fig_name = f"{base_name}_{params_str}.png"
    fig_path = os.path.join(RESULTS_DIR, method_folder, fig_name)
    figure.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(figure)

    # Sauvegarder l'image traitée
    img_name = f"{base_name}_{params_str}_processed.png"
    img_path = os.path.join(RESULTS_DIR, method_folder, img_name)
    cv2.imwrite(img_path, processed_image)

def create_comparison_grid(image_path):
    """
    Créer une grille de comparaison pour une image.
    """
    original = load_image(image_path)
    img_name = os.path.basename(image_path)
    base_name = os.path.splitext(img_name)[0]

    # Résultats représentatifs
    equalized = histogram_equalization(original)
    linear = linear_transformation(original, 1.5, 0)
    gamma = gamma_correction(original, 0.5)

    fig, axes = plt.subplots(4, 2, figsize=(20, 20))
    fig.suptitle(f'Comparaison des Méthodes - {img_name}', fontsize=16)

    methods = [
        ('Originale', original),
        ('Égalisation Histogramme', equalized),
        ('Transformation Linéaire (alpha=1.5, beta=0)', linear),
        ('Correction Gamma (gamma=0.5)', gamma)
    ]

    for i, (title, img) in enumerate(methods):
        axes[i, 0].imshow(img, cmap='gray')
        axes[i, 0].set_title(title)
        axes[i, 0].axis('off')

        hist = calculate_histogram(img)
        axes[i, 1].plot(hist, color='black')
        axes[i, 1].set_title(f'Histogramme - {title}')
        axes[i, 1].set_xlabel('Valeur de Pixel')
        axes[i, 1].set_ylabel('Fréquence')
        axes[i, 1].grid(True)

    plt.tight_layout()
    comp_path = os.path.join(RESULTS_DIR, 'comparisons', f'{base_name}_comparison.png')
    fig.savefig(comp_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def main():
    """
    Pipeline principal d'exécution.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, 'histogram_equalization'), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, 'linear_transformation'), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, 'gamma_correction'), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, 'comparisons'), exist_ok=True)

    images = ['images4.PNG', 'images5.JPG', 'images8.JPG', 'images10.JPG']

    for img_name in images:
        img_path = os.path.join(IMAGE_DIR, img_name)
        original = load_image(img_path)

        # Égalisation d'histogramme
        equalized = histogram_equalization(original)
        fig = visualize_results(original, equalized, 'Égalisation d\'Histogramme', 'equalized')
        save_result(fig, equalized, img_name, 'histogram_equalization', 'equalized')

        # Transformation linéaire
        linear_params = [
            (1.5, 0),
            (2.0, 0),
            (1.5, 30),
            (2.5, -20)
        ]
        for alpha, beta in linear_params:
            processed = linear_transformation(original, alpha, beta)
            params_str = f'alpha{alpha}_beta{beta}'
            fig = visualize_results(original, processed, 'Transformation Linéaire', params_str)
            save_result(fig, processed, img_name, 'linear_transformation', params_str)

        # Correction gamma
        gamma_values = [0.5, 0.8, 1.5, 2.2]
        for gamma in gamma_values:
            processed = gamma_correction(original, gamma)
            params_str = f'gamma{gamma}'
            fig = visualize_results(original, processed, 'Correction Gamma', params_str)
            save_result(fig, processed, img_name, 'gamma_correction', params_str)

    # Génération des comparaisons
    for img_name in images:
        create_comparison_grid(os.path.join(IMAGE_DIR, img_name))

if __name__ == '__main__':
    main()