# CORRECTIONS — exécution de `scripts/run_ameliorations.py`

Journal de l'exécution autonome (session du 2026-11-22). Heures locales.

## Préparation

- **23:36** — Vérifications :
  - `outputs\finetuned\kitti_meteo\yolov8m__base.pt` (52 103 250 octets) : présent.
  - `outputs\finetuned\kitti_meteo\rtdetr_l__base.pt` (66 634 877 octets) : présent.
  - Environnement `robustness-cnn-vs-transformer\.venv-1` activé ; `KITTI_DIR = ...\robustness-cnn-vs-transformer\data\kitti`.
- **23:36** — Lancement en arrière-plan : `python scripts/run_ameliorations.py` (options par défaut : epochs 15, imgsz 960, batch 4, n-eval 1000, n-qualite 200).
- **23:43** — Contrôle :
  - Le journal contient un démarrage antérieur à 23:31:54 (lancement précédent, plus aucun processus actif) et des lignes de démarrage doublées à 23:36:06.
  - Une seule chaîne de processus est active (lanceur venv → interpréteur → `evaluate.py`), donc il n'y a pas d'exécution concurrente.
  - Étape en cours : `severites`. GPU utilisé à 57 %.

## Avancement

- **00:05 (23/11)** — Étape `severites` (évaluation) terminée en 29,3 min (code 0). Démarrage de `analyze.py --scenario kitti_meteo_severites`.
- **00:08** — Analyse terminée en 3,1 min (code 0). Démarrage de `figures_severites.py`.
- **00:08** — Figures terminées en moins de 0,1 min (code 0). J'ai vérifié qu'elles existent : 4 fichiers `sev_*.png` de 83 à 109 Ko.
- **00:08** — Étape `meteo` : début de l'entraînement de yolov8m (`--from-coco --epochs 15 --imgsz 960 --batch 4`).
- **01:51** — Entraînement de yolov8m terminé en 102,9 min (code 0). Début de l'entraînement de rtdetr_l (mêmes paramètres, batch 4).
- **05:23** — Entraînement de rtdetr_l terminé en 211,7 min (code 0), avec batch 4 et sans manque de mémoire GPU. Étape `eval` : début de l'évaluation des modèles « météo » (`evaluate.py --scenario kitti_meteo_severites --n-eval 1000`).
- **06:06** — Évaluation des modèles « météo » terminée en 42,9 min (code 0). Démarrage de `analyze.py --scenario kitti_meteo_severites`.
- **06:12** — Analyse terminée en 6,2 min (code 0), puis figures (code 0). Étape `qualite` : démarrage de `qualite_simulation.py --n 200` (PSNR et SSIM).

- **06:17** — Étape `qualite` terminée en 5,5 min (code 0). Le processus principal s'est terminé avec le code 0.

## Incidents et corrections

Aucun incident. Aucune relance n'a été nécessaire, aucun fichier de code n'a été modifié et aucun fichier de `outputs\` ou `data\` n'a été supprimé ou déplacé. Les paramètres par défaut ont été conservés : 15 époques, imgsz 960, batch 4, n-eval 1000, n-qualite 200.

Remarque : le journal ne contient pas de ligne littérale « DONE ameliorations ». Le script se termine par `[06:17:50] Tout est terminé. Figures : … ; qualité : …`. Les quatre étapes ont toutes renvoyé le code 0 et le journal ne contient aucun `Traceback` ni `Error`.

## Durées

| Étape | Durée |
| --- | --- |
| severites : évaluation des modèles de base | 29,3 min |
| severites : analyse et figures | 3,1 min |
| meteo : entraînement de yolov8m | 102,9 min |
| meteo : entraînement de rtdetr_l | 211,7 min |
| eval : évaluation des modèles « météo » | 42,9 min |
| eval : analyse et figures | 6,2 min |
| qualite : PSNR et SSIM | 5,5 min |
| **Total** (23:36 → 06:17) | **≈ 6 h 42** |

## Fichiers produits

`outputs\results\kitti_meteo_severites\tables\`

- `amelioration.csv`
- `ap_par_classe.csv`
- `ecart_domaine.csv`
- `resultats.csv`
- `severites.csv`

`outputs\results\kitti_meteo_severites\figures\`

- `sev_brouillard.png`, `sev_pluie.png`, `sev_nuit.png`, `sev_courbes.png`
- `sev_robuste_brouillard.png`, `sev_robuste_pluie.png`, `sev_robuste_nuit.png`
- et aussi : `fig1_domaines.png`, `fig2_source_vs_cible.png`, `fig3_degradation.png`, `fig4_ap_par_classe.png`, `fig7_exemples.png`

`outputs\qualite_simulation\`

- `qualite_fidelite.csv`
- `qualite_fidelite.png`

## Résumé de `tables\severites.csv`

`severites.csv` compte 72 lignes : 4 modèles × 3 effets × 6 niveaux de sévérité (0 = image d'origine, puis 1 à 5). Chaque ligne donne la mAP50-95 et la baisse en % par rapport à la sévérité 0.

Valeurs à la sévérité 0 :

| Modèle | mAP50-95 |
| --- | --- |
| yolov8m__base | 0,721 |
| yolov8m__meteo | 0,707 |
| rtdetr_l__base | 0,680 |
| rtdetr_l__meteo | 0,680 |

Le réentraînement « météo » coûte environ 1,3 point de mAP à YOLOv8m sur les images d'origine. Il ne change rien pour RT-DETR-L.

Valeurs à la sévérité maximale (5), mAP50-95 et baisse :

| Effet | yolov8m base | yolov8m météo | rtdetr_l base | rtdetr_l météo |
| --- | --- | --- | --- | --- |
| Brouillard | 0,593 (−17,7 %) | 0,691 (−2,3 %) | 0,583 (−14,3 %) | 0,659 (−3,0 %) |
| Pluie | 0,013 (−98,3 %) | 0,571 (−19,2 %) | 0,105 (−84,6 %) | 0,536 (−21,2 %) |
| Nuit | 0,346 (−51,9 %) | 0,620 (−12,4 %) | 0,453 (−33,4 %) | 0,612 (−9,9 %) |

Points saillants :

- **La pluie est la perturbation la plus destructrice** pour les modèles de base : yolov8m s'effondre presque complètement dès la sévérité 4 (−88 %). Pour les trois effets, RT-DETR-L de base se dégrade moins que YOLOv8m de base aux fortes sévérités (pluie s5 : −84,6 % contre −98,3 % ; nuit s5 : −33,4 % contre −51,9 %).
- **Le réentraînement « météo » réduit fortement la dégradation** pour les deux architectures. À la sévérité 5, la baisse passe sous 3 % au brouillard, autour de 20 % à la pluie et entre 10 et 12 % à la nuit. Une fois réentraînés, les deux modèles se valent : YOLOv8m reste légèrement devant en mAP absolue, et RT-DETR-L se dégrade un peu moins à la nuit.
- Pour la nuit à la sévérité 1, les modèles « météo » ont une baisse légèrement négative (−0,4 % et −0,3 %), c'est-à-dire un gain sans importance.

PSNR et SSIM (`qualite_fidelite.csv`, 200 images) : le SSIM diminue régulièrement avec la sévérité pour les trois effets. À la sévérité 5, il vaut 0,49 pour le brouillard, 0,26 pour la pluie et 0,08 pour la nuit. Le PSNR va de 23,1 dB (pluie s1) à 7,4 dB (brouillard et nuit s5). La sévérité simulée suit donc bien une dégradation croissante de l'image.
