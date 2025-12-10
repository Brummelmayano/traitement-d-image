# Traitement d'Images - TP1 et TP2

Projet de traitement d'images implémentant la correction de contraste et les filtres de réduction de bruit/détection de contours.

## Structure du Projet

```
├── TP1/
│   ├── tp1_contrast_correction.py    # Script de correction de contraste
│   ├── rapport_tp1.tex              # Rapport LaTeX TP1
│   ├── rapport_tp1.pdf              # Rapport compilé TP1
│   ├── images4.PNG                  # Image test 1
│   ├── images5.JPG                  # Image test 2
│   ├── images8.JPG                  # Image test 3
│   ├── images10.JPG                 # Image test 4
│   └── results/                     # Résultats générés
│       ├── comparisons/             # Figures de comparaison
│       ├── histogram_equalization/  # Résultats égalisation
│       ├── linear_transformation/   # Résultats transformation linéaire
│       └── gamma_correction/        # Résultats correction gamma
├── TP2/
│   ├── tp2_noise_reduction.py       # Script de réduction de bruit
│   ├── tp2_edge_detection.py        # Script de détection de contours
│   ├── rapport_tp2.tex              # Rapport LaTeX TP2
│   ├── rapport_tp2.pdf              # Rapport compilé TP2
│   ├── tp21.png                     # Image test 1
│   ├── tp22.png                     # Image test 2
│   ├── tp23.png                     # Image test 3
│   ├── tp24.png                     # Image test 4
│   └── results/                     # Résultats générés
│       ├── comparisons/             # Figures de comparaison filtres
│       ├── mean_filter/             # Résultats filtre moyenneur
│       ├── gaussian_filter/         # Résultats filtre gaussien
│       ├── median_filter/           # Résultats filtre médian
│       ├── max_filter/              # Résultats filtre maximum
│       ├── min_filter/              # Résultats filtre minimum
│       ├── gradient_edge/           # Résultats détection gradient
│       ├── canny_edge/              # Résultats détection Canny
│       └── edge_comparisons/        # Figures de comparaison contours
├── images.png                       # Logo universitaire
└── README.md                        # Ce fichier
```

## TP1 : Correction de Contraste

### Méthodes Implémentées
- **Égalisation d'histogramme** : Redistribution uniforme des intensités (OpenCV)
- **Transformation linéaire** : Ajustement contraste/luminosité (implémentation manuelle)
- **Correction gamma** : Ajustement non-linéaire (implémentation manuelle)

### Exécution
```bash
cd TP1
python tp1_contrast_correction.py
```

### Rapport
- `rapport_tp1.pdf` : Analyse des méthodes et résultats

## TP2 : Filtres de Réduction de Bruit et Détection de Contours

### Méthodes Implémentées

#### Réduction de Bruit
- **Filtre moyenneur** : Lissage uniforme
- **Filtre gaussien** : Lissage pondéré
- **Filtre médian** : Élimination bruit impulsionnel
- **Filtres morphologiques** : Maximum (dilatation), Minimum (érosion)

#### Détection de Contours
- **Gradient Sobel** : Calcul magnitude avec seuillage
- **Canny** : Algorithme complet avec hystérésis

### Exécution
```bash
cd TP2
python tp2_noise_reduction.py      # Filtres de bruit
python tp2_edge_detection.py       # Détection de contours
```

### Rapport
- `rapport_tp2.pdf` : Analyse comparative des méthodes

## Dépendances

- Python 3.x
- OpenCV (`cv2`)
- NumPy
- Matplotlib
- LaTeX (pour compilation des rapports)

### Installation
```bash
pip install opencv-python numpy matplotlib
```

## Compilation des Rapports

```bash
# TP1
cd TP1 && pdflatex rapport_tp1.tex

# TP2
cd TP2 && pdflatex rapport_tp2.tex
```

## Auteur

DUASENGE MAYANO Brummel

## Licence

Projet académique - Tous droits réservés.