# Détecteurs CNN et Transformer face au changement de domaine

Étude sur KITTI avec météo simulée : YOLOv8-M (CNN) contre RT-DETR-L (Transformer).

Module Deep Learning, ESMT Dakar, année 2026 2027
Auteurs : Cheick Abdoul Aziz BOUGOUM et Grace Magdala Wendyam SISSAO
Encadrant : Dr KEITA

## Protocole

* Les deux modèles partent des poids COCO et sont affinés de la même façon (15 époques) sur 5 985 images KITTI par temps clair.
* Test sur 1 000 autres images, telles quelles puis perturbées (brouillard, pluie, nuit, sévérités 1 à 5).
* Même graine par image, seuil de confiance choisi sur la source puis gelé.

![Pipeline](figures/pipeline_phase_a.png)

## Sévérité des perturbations (mAP@50:95, plus haut = meilleur)

| Condition | YOLOv8-M | RT-DETR-L |
|---|---|---|
| Temps clair | 0,72 | 0,68 |
| Brouillard 5 | 0,59 | 0,58 |
| Pluie 3 | 0,29 | 0,32 |
| Pluie 5 | 0,01 | 0,10 |
| Nuit 4 | 0,51 | 0,56 |
| Nuit 5 | 0,35 | 0,45 |

Le Transformer ne résiste mieux qu'aux fortes dégradations de pluie et de nuit.

![Résultats principaux](figures/resultats_phase_a.png)
![Brouillard](figures/severite_brouillard.png)
![Pluie](figures/severite_pluie.png)
![Nuit](figures/severite_nuit.png)

## Qualité de la simulation

* L'intensité (PSNR, SSIM) ne prédit pas la difficulté : le brouillard 5 modifie fortement les pixels (7,4 dB) pour 14 à 18 % de mAP perdus, la pluie 3 les modifie moins (18 dB) pour 53 à 60 % perdus.
* Le réalisme (KID et CLIP face à BDD100K) reste limité : nuit trop simple, pluie exagérée aux fortes sévérités, brouillard non reconnu.

![PSNR et SSIM](figures/intensite_psnr_ssim.png)
![KID et CLIP](figures/realisme_kid_clip.png)

## Entraînement avec la météo simulée

Une image d'entraînement sur deux est perturbée, avec la même recette pour les deux modèles.

| Pluie 5 (mAP@50:95) | Avant | Après |
|---|---|---|
| YOLOv8-M | 0,01 | 0,57 |
| RT-DETR-L | 0,10 | 0,54 |

Par temps clair, le coût est nul pour RT-DETR-L (0,680) et faible pour YOLOv8-M (de 0,721 à 0,707).

![Robustesse sous la pluie](figures/robustesse_pluie.png)
![Bilan](figures/bilan_robustesse.png)

Pour ces conditions connues, les données d'entraînement comptent plus que l'architecture.

## Reproduire les expériences

Python 3.10 à 3.13, GPU NVIDIA conseillé. Avec un GPU, installer d'abord PyTorch CUDA.

```bash
python -m venv .venv
source .venv/bin/activate    # Windows PowerShell : .venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/setup_data.py
python scripts/run.py --scenario kitti_meteo --level 1 --no-aug --epochs 15 --imgsz 960 --batch 4
python scripts/run_ameliorations.py
```

La partie améliorations a pris environ 6 h 42 ([journal d'exécution](docs/journal_execution.md)).

## Contenu du dépôt

`dshift/` (bibliothèque), `scripts/` (entraînement, évaluation, analyse), `notebooks/` (Kaggle, Colab), `demo/` (interface et vidéo), `results/` (tableaux CSV et figures), `docs/`.

Réalisme (images réelles BDD100K à fournir, `pip install transformers` pour CLIP) :

```bash
python scripts/realisme_simulation.py --n 300 --reel clair=<dossier> nuit=<dossier> pluie=<dossier> brouillard=<dossier> --clip
```

Composants tiers : Ultralytics est distribué sous licence AGPL 3.0.

## Démonstration

[Voir la vidéo](demo/demo.mp4)

Interface interactive : `pip install -r requirements-demo.txt` puis `python demo/app.py` (poids affinés non inclus).

## Limites et perspectives

* La météo est simulée et en partie irréaliste.
* La référence réelle de brouillard est peu fiable (CLIP : 0,19 en brouillard, 0,43 en nuit).
* La robustesse vaut pour des conditions connues à l'entraînement, pas pour l'inconnu.
* Une seule graine d'entraînement : pas d'intervalles de confiance.
* À faire : tests sur BDD100K, Foggy Cityscapes et ACDC, simulations plus physiques.

## Données

KITTI (licence CC BY-NC-SA 3.0, usage non commercial) pour les images et la vidéo. BDD100K pour la comparaison de réalisme. Les jeux de données ne sont pas inclus dans ce dépôt.
