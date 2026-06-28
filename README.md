# ESRGAN reproduction

Reproduction PyTorch de l'article :

Wang et al., "ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks",
ECCV Workshops 2018.

Objectif du projet : rester compatible avec les choix techniques de l'article pour
ESRGAN x4, avec un seul écart volontaire : le downsampling bicubique utilise
`PIL.Image.BICUBIC` au lieu du bicubique MATLAB.

## Structure

```text
ESRGAN/
├── configs/                           # Configurations des entraînements
│   ├── train_psnr.yaml
│   └── train_esrgan.yaml
├── data/
│   ├── datasets.py                    # Dataset PyTorch et couples LR/HR
│   └── datasets/                      # Données locales non versionnées
│       ├── archives/                  # Archives téléchargées
│       ├── DIV2K_valid_HR/
│       ├── DIV2K_valid_LR_bicubic_X4/
│       ├── ESRGAN_fused/HR/           # Dataset HR fusionné d'entraînement
│       ├── Flickr2K_train_HR/
│       ├── OutdoorSceneTrain_v2/
│       └── PIRM/
├── models/
│   ├── blocks.py                      # RDB et RRDB
│   ├── generator_esrgan.py            # Generateur RRDBNet x4
│   └── discriminator_ragan.py         # Discriminateur VGG128
├── losses/
│   ├── perceptual_loss.py             # Perte perceptuelle VGG19
│   └── gan_loss.py                    # Perte relativiste RaGAN
├── utils/
│   ├── image_utils.py                 # Sauvegarde et utilitaires image
│   └── reproducibility.py             # Graines et mode déterministe
├── scripts/
│   ├── train/                         # Entraînement, finetuning et contrôles
│   ├── eval/                          # Évaluation PSNR et SSIM
│   ├── inference/                     # Inférence PSNR/ESRGAN
│   ├── visualization/                 # Comparaisons, crops et heatmaps
│   └── pirm/                          # Préparation, interpolation, PI et PIRM
├── notebooks/
│   └── analyse_donnees_esrgan.ipynb   # Analyse des datasets
├── report/
│   └── rapport.pdf                    # Rapport anonymisé avec résultats détaillés
├── checkpoints/                       # Poids produits par les entraînements
│   ├── psnr/
│   ├── esrgan/
│   └── interp/
├── results/
│   ├── psnr/                          # Images produites par le modèle PSNR
│   ├── esrgan/                        # Images produites par ESRGAN
│   ├── comparisons/                   # Comparaisons et cartes d'erreur
│   ├── pirm/                          # Sorties et metriques PIRM
│   └── annexes/                       # Courbes utilisées dans le rapport
├── external/
│   └── PIRM2018/                      # Évaluation MATLAB officielle PIRM
├── environment.yml                    # Environnement Conda reproductible
└── README.md
```

Les contenus volumineux de `data/datasets`, `checkpoints`, `results` et
`external/PIRM2018` sont résumés dans cette vue et ne sont pas détaillés fichier
par fichier.

## Résultats

Les résultats expérimentaux, les comparaisons visuelles, les courbes
d'entraînement et l'analyse complète sont disponibles dans
[`report/rapport.pdf`](report/rapport.pdf).

## Compatibilité article

| Élément | Article | Projet |
| --- | --- | --- |
| Facteur SR | x4 | x4 |
| Générateur | SRResNet high-level + RRDB | `ESRGANGenerator` |
| Blocs | RRDB, 3 RDB imbriqués | `RRDB` |
| RDB | 5 convolutions denses | `ResidualDenseBlock5C` |
| BatchNorm générateur | Non | Non |
| Upsampling | nearest + conv | nearest + conv |
| Residual scaling | Oui | `0.2` |
| Initialisation réduite | Oui | Kaiming * `0.1` |
| Discriminateur | Relativistic average GAN | `RelativisticAverageGANLoss` |
| Perte perceptuelle | VGG avant activation | VGG19 before `relu5_4` |
| Perte totale | `Lpercep + lambda * Lgan + eta * L1` | Identique |
| `lambda` | `5e-3` | `5e-3` |
| `eta` | `1e-2` | `1e-2` |
| Patch HR | `128 x 128` | `128 x 128` |
| Batch size | `16` | `16` effectif |
| Pretrain PSNR | L1 | L1 |
| LR PSNR | `2e-4` | `2e-4` |
| Decay PSNR | /2 tous les `200k` | /2 à `200k`, `400k` |
| LR ESRGAN | `1e-4` | `1e-4` |
| Decay ESRGAN | /2 à `50k`, `100k`, `200k`, `300k` | Identique |
| Datasets | DIV2K + Flickr2K + OST | DIV2K + Flickr2K + OST |
| Downsampling LR | Bicubique MATLAB | `PIL.Image.BICUBIC` |

## Installation

Création recommandée de l'environnement reproductible :

```bash
conda env create -f environment.yml
conda activate gpu13
```

## Préparation GitHub

Les poids, datasets, résultats et journaux locaux sont exclus par `.gitignore`.
Le dépôt public doit donc contenir le code, les configurations, le README et les
scripts reproductibles, mais pas les fichiers volumineux générés localement.

Avant le premier push, vérifier que le dossier Git est initialisé correctement :

```bash
git init
git status --short
```

Si des checkpoints ou datasets apparaissent dans `git status`, ne pas les
committer : ils doivent rester locaux ou être publiés séparément comme artefacts.

## Données

### Téléchargement des datasets


| Dataset | Rôle | Source et archive | Dossier attendu sous `data/datasets` | Images attendues | Vérification |
| --- | --- | --- | --- | ---: | --- |
| DIV2K train HR | Entraînement | [Source officielle ETHZ](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip), `DIV2K_train_HR.zip` | `DIV2K_train_HR/` | 800 | HTTP 206, ZIP |
| DIV2K validation HR | Évaluation | [Source officielle ETHZ](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip), `DIV2K_valid_HR.zip` | `DIV2K_valid_HR/` | 100 | HTTP 206, ZIP |
| DIV2K validation LR x4 | Inférence et comparaisons | [Source officielle ETHZ](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_LR_bicubic_X4.zip), `DIV2K_valid_LR_bicubic_X4.zip` | `DIV2K_valid_LR_bicubic_X4/DIV2K_valid_LR_bicubic/X4/` | 100 | HTTP 206, ZIP |
| Flickr2K | Entraînement | [Archive officielle EDSR](https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar), `Flickr2K.tar`; [miroir Hugging Face testé](https://huggingface.co/datasets/yangtao9009/Flickr2K/resolve/main/Flickr2K.zip?download=true), `Flickr2K.zip` | `Flickr2K/` (miroir), `Flickr2K/Flickr2K_HR/` (officiel) ou `Flickr2K_train_HR/` | 2 650 | Officiel confirmé mais serveur indisponible pendant le test ; miroir HTTP 206, ZIP de 11,6 Go |
| OST | Entraînement | [Projet officiel SFTGAN](https://mmlab.ie.cuhk.edu.hk/projects/SFTGAN/), puis [Google Drive](https://drive.google.com/drive/folders/1iZfzAxAwOpeutz27HC56_y5RNqnsPPKr) ou [Baidu](https://pan.baidu.com/s/1neUq5tZ4yTnOEAntZpK_rQ) | `OutdoorSceneTrain_v2/` | 10 324 dans la version utilisée | Pages HTTP 200, téléchargement manuel |
| PIRM (optionnel) | Évaluation perceptuelle | [Archive PIRM](https://www.dropbox.com/scl/fi/cmcho8ohzv3wdral1f3a4/PIRM_dataset.zip?rlkey=8efg8qdkufaq1btdzdf77n2jx&e=1&dl=1), `PIRM_dataset.zip` | `PIRM/Validation/` et `PIRM/Test/` | 100 par split | HTTP 206 après redirection Dropbox |


### Vérification des dossiers extraits

Vérifier les nombres d'images avant de construire le dossier fusionné :

```bash
find data/datasets/DIV2K_train_HR -maxdepth 1 -type f | wc -l
find data/datasets/DIV2K_valid_HR -maxdepth 1 -type f | wc -l
find data/datasets/DIV2K_valid_LR_bicubic_X4 -type f -name '*.png' | wc -l
find data/datasets/Flickr2K -type f -name '*.png' | wc -l
find data/datasets/OutdoorSceneTrain_v2 -type f | wc -l
find data/datasets/PIRM/Validation/Original -maxdepth 1 -type f | wc -l
find data/datasets/PIRM/Test/Original -maxdepth 1 -type f | wc -l
```

Les valeurs attendues sont respectivement `800`, `100`, `100`, `2650`,
`10324`, `100` et `100`.

Le script de fusion fonctionne en dry-run par défaut et ne modifie aucun
fichier. Cette commande vérifie les sources et affiche le plan de fusion :

```bash
python scripts/pirm/build_fused_dataset.py \
  --root data/datasets \
  --fused_dir data/datasets/ESRGAN_fused/HR
```

La variante stricte échoue si DIV2K ne contient pas 800 images ou Flickr2K
2 650 images :

```bash
python scripts/pirm/build_fused_dataset.py \
  --root data/datasets \
  --fused_dir data/datasets/ESRGAN_fused/HR \
  --strict
```

Après vérification, ajouter `--apply` pour créer les liens symboliques dans
`data/datasets/ESRGAN_fused/HR`.

Le dossier d'entraînement est :

```text
data/datasets/ESRGAN_fused/HR/
```

Il contient les images HR de DIV2K, Flickr2K et OST. Les images LR sont générées
à la volée par downsampling bicubique PIL x4.


## Vérification rapide

Vérifier PyTorch/CUDA :

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA non disponible')"
```

Vérifier le dataset et les shapes :

```bash
python scripts/train/sanity_check_esrgan.py \
  --hr_dir data/datasets/ESRGAN_fused/HR \
  --batch_size 4 \
  --num_images 8 \
  --num_workers 0
```

## Entraînement PSNR

Test court :

```bash
python scripts/train/train_psnr.py \
  --hr_dir data/datasets/ESRGAN_fused/HR \
  --save_dir checkpoints/psnr_test \
  --num_iters 100 \
  --batch_size 8 \
  --patch_size 128 \
  --num_workers 4 \
  --seed 42
```

Entraînement complet conseillé pour i7 + RTX 3060 12 Go :

```bash
python scripts/train/train_psnr.py \
  --hr_dir data/datasets/ESRGAN_fused/HR \
  --save_dir checkpoints/psnr \
  --num_iters 400000 \
  --batch_size 16 \
  --patch_size 128 \
  --num_workers 8 \
  --seed 42
```

## Évaluation PSNR

```bash
python scripts/eval/eval_checkpoints.py \
  --hr_dir data/datasets/DIV2K_valid_HR \
  --ckpt_dir checkpoints/psnr
```

Le meilleur checkpoint est `psnr_iter_350000.pth`.

## Entraînement ESRGAN

Test court :

```bash
python scripts/train/train_esrgan.py \
  --hr_dir data/datasets/ESRGAN_fused/HR \
  --psnr_ckpt checkpoints/psnr/psnr_iter_350000.pth \
  --save_dir checkpoints/esrgan_test \
  --num_iters 100 \
  --batch_size 4 \
  --patch_size 128 \
  --num_workers 4 \
  --accum_steps 2 \
  --seed 42
```

Entraînement complet conseillé pour i7 + RTX 3060 12 Go :

```bash
python scripts/train/train_esrgan.py \
  --hr_dir data/datasets/ESRGAN_fused/HR \
  --psnr_ckpt checkpoints/psnr/psnr_iter_350000.pth \
  --save_dir checkpoints/esrgan \
  --num_iters 300000 \
  --batch_size 8 \
  --patch_size 128 \
  --num_workers 8 \
  --accum_steps 2 \
  --seed 42
```

Entraînement complet. Le batch physique est `8`, mais `--accum_steps 2` garde
un batch effectif de `16`, comme dans l'article :


AMP est activé par défaut sur CUDA. Pour le désactiver :

```bash
--no_amp
```

## Reproductibilité

Les scripts d'entraînement acceptent `--seed` pour fixer Python, NumPy,
PyTorch et les workers du DataLoader. La valeur par défaut est `42`.

```bash
--seed 42
```

Pour demander des kernels plus déterministes, ajouter `--deterministic`. Cette
option peut ralentir l'entraînement et des différences mineures peuvent rester
selon le GPU, CUDA et les bibliothèques bas niveau.

```bash
--seed 42 --deterministic
```

## Évaluation

Évaluation déterministe pleine image, sans crop aléatoire ni augmentation. Par
défaut, PSNR/SSIM sont calculés sur le canal Y avec un crop de bordure de 4 px.

```bash
python scripts/eval/eval_checkpoints.py \
  --hr_dir data/datasets/DIV2K_valid_HR \
  --ckpt_dir checkpoints/esrgan
```

Pour évaluer en RGB :

```bash
python scripts/eval/eval_checkpoints.py \
  --hr_dir data/datasets/DIV2K_valid_HR \
  --ckpt_dir checkpoints/esrgan \
  --rgb
```

## Inférence

```bash
python scripts/inference/inference_esrgan.py \
  --lr_dir data/datasets/DIV2K_valid_LR_bicubic_X4/DIV2K_valid_LR_bicubic/X4 \
  --ckpt checkpoints/esrgan/esrgan_final.pth \
  --out_dir results/esrgan/DIV2K_valid
```

## Protocole PIRM

Le projet contient maintenant un pipeline PIRM local. Le script vérifie la
présence du dataset PIRM et peut le télécharger automatiquement depuis l'URL
Dropbox configurée si `data/datasets/PIRM` est absent.

### Évaluation PIRM locale complète

Dry-run, sans créer de fichiers :

```bash
python scripts/pirm/run_pirm_validation.py \
  --dry_run
```

Exécution complète sur `PIRM/Validation` :

```bash
python scripts/pirm/run_pirm_validation.py
```

Ce script effectue les étapes suivantes :

1. vérifie ou télécharge `data/datasets/archives/PIRM_dataset.zip`;
2. extrait/vérifie `data/datasets/PIRM/Validation`;
3. génère les sorties PSNR sur PIRM validation;
4. génère les sorties ESRGAN sur PIRM validation;
5. crée le checkpoint interpolé PSNR/ESRGAN;
6. génère les sorties interpolées;
7. applique la back-projection;
8. calcule PSNR/SSIM PIRM-like avec `scripts/pirm/evaluate_pirm.py`.

Les résultats sont écrits dans :

```text
results/pirm/validation_psnr_iter_350000/
results/pirm/validation_esrgan_iter_250000/
results/pirm/validation_interp_alpha_0.8/
results/pirm/validation_interp_alpha_0.8_bp/
results/pirm/metrics/
```

Options utiles:

```bash
python scripts/pirm/run_pirm_validation.py \
  --overwrite
```

```bash
python scripts/pirm/run_pirm_validation.py \
  --no_download
```

### Préparation pour l'évaluation officielle MATLAB

L'évaluation officielle Ma/NIQE/PI du challenge PIRM se fait avec l'outil
MATLAB externe `PIRM2018`. Le projet peut préparer les dossiers attendus par cet
outil.

Dry-run :

```bash
python scripts/pirm/prepare_pirm_official_eval.py
```

Création effective des liens symboliques :

```bash
python scripts/pirm/prepare_pirm_official_eval.py \
  --sr_dir results/pirm/validation_interp_alpha_0.8_bp \
  --mode symlink \
  --apply
```

Le script prépare :

```text
external/PIRM2018/self_validation_HR/
external/PIRM2018/your_results/
```

Ensuite, installer l'outil officiel si ce n'est pas déjà fait :

```bash
mkdir -p external
git clone https://github.com/roimehrez/PIRM2018 external/PIRM2018
git clone https://github.com/chaoma99/sr-metric external/PIRM2018/utils/sr-metric-master
```

Puis lancer depuis le terminal :

```bash
cd external/PIRM2018
matlab -batch "evaluate_results"
```

Ou depuis l'interface MATLAB :

```matlab
cd('/home/patrice/4-RCP211/ESRGAN/external/PIRM2018')
evaluate_results
```

### Ma, NIQE et Perceptual Index

Le Perceptual Index PIRM est:

```text
PI = 0.5 * ((10 - Ma) + NIQE)
```

Les scores Ma/NIQE/PI strictement officiels doivent venir de l'outil MATLAB
PIRM. Le script Python `evaluate_pirm.py` calcule PSNR/SSIM et peut combiner des
scores Ma/NIQE fournis en CSV, mais il ne remplace pas l'évaluation officielle
du challenge.

Sans licence MATLAB, remplir les gabarits suivants avec des scores officiels
externes :

```text
results/pirm/metrics/official_ma.csv
results/pirm/metrics/official_niqe.csv
```

Deux formats sont acceptés :

```csv
filename,score
1.png,7.1234
2.png,7.0456
```

ou, si seule une moyenne officielle est disponible:

```csv
filename,score
__mean__,7.1234
```

Puis lancer:

```bash
python scripts/pirm/evaluate_pirm.py \
  --sr_dir results/pirm/validation_interp_alpha_0.8_bp \
  --hr_dir data/datasets/PIRM/Validation/Original \
  --ma_csv results/pirm/metrics/official_ma.csv \
  --niqe_csv results/pirm/metrics/official_niqe.csv
```

## Note importante sur les checkpoints

La version actuelle du code utilise le RRDBNet strictement conforme à
l'architecture ESRGAN : RRDB + upsampling nearest-conv + `conv_hr` + `conv_last`.
Les checkpoints produits avec une ancienne architecture ne sont pas compatibles
et doivent être recréés par pré-entraînement PSNR puis fine-tuning ESRGAN.
