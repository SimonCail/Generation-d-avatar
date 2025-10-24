# 🧠 Générateur d’avatars et de visuels IA

# 👨‍💻 Equipe
- Cornet Benjamin
- Morel Mathias
- Andries Jules
- Caillieret Simon
- Markwitz Clement 
- Zawadzki Alwin


## 🎯 Objectif du projet
Ce projet a pour but de **générer automatiquement des avatars et des visuels de posts** à partir de simples descriptions textuelles ou d’images, en exploitant plusieurs techniques de génération d’images par IA.
Il intègre plusieurs pipelines de génération :

- 📝 ***Text-to-Image (Txt2Img)*** - génération d’images à partir d’un prompt textuel

- 🖼️ ***Image-to-Image (Img2Img)*** - transformation d’une image existante

- 🎭 ***Inpainting*** - remplissage ou modification ciblée d’une image

- 🧠 ***LoRA*** - adaptation fine du modèle avec des styles ou thèmes spécifiques

- 🎞️ ***Animation (AnimateDiff)*** - création de petites animations cohérentes à partir d’un prompt

- ↔️ ***Interpolation*** - création d'animations par interpolation entre des prompts ou concepts

Le système évalue ensuite les images générées selon leur qualité esthétique *(netteté, contraste, composition)* et conserve les meilleures pour l’affichage ou la galerie.


## 🧩 Fonctionnalités principales

| Objectif                       | Description                                                                                   |
|---------------------------------|----------------------------------------------------------------------------------------------|
| 🧑‍🎨 Génération d’avatars       | Créer des avatars réalistes à partir d’un texte ou d’une image de référence.                 |
| 🖋️ Génération de visuels de posts| Produire automatiquement des images pour illustrer des publications textuelles.              |
| ⚙️ Prompt Engineering           | Améliorer automatiquement les prompts utilisateurs pour obtenir des rendus plus détaillés, cinématiques et cohérents. |
| 🧠 Mode LoRA                    | Appliquer des styles personnalisés grâce à des modèles légers (Low-Rank Adaptation).         |
| 🎬 Animation                    | Générer de courtes animations cohérentes à partir d’un prompt texte.                        |
| 🪣 Caching intelligent          | Utiliser un cache disque (DiskCache) pour éviter la régénération d’images déjà produites.   |
| 💎 Classement         | Évaluer et trier les images générées selon leur netteté, contraste et composition.           |
| 🌐 Interface web intuitive      | Permettre à l’utilisateur d’interagir avec le générateur via une interface HTML simple et claire. |
| 🐳 Déploiement Dockerisé        | Fournir un déploiement complet (frontend + backend) via Docker Compose et CI/CD GitLab.      |

## 🏗️ Structure du projet

````text
projet_sae_s5/
│
├── docker-compose.yml           # Déploiement multi-conteneurs (frontend + backend)
├── requirements.txt             # Dépendances Python
├── src/
│   ├── main.py                  # Point d’entrée du backend FastAPI
│   ├── frontend/                # Frontend statique (pages HTML)
│   │   ├── avatar-creator.html
│   │   └── post.html
│   │
│   └── components/              # Modules de génération et classification
│       ├── dream_scene_function/
│       └── utils/
│
└── static/                      # Images et animations générées
````

## ⚙️ Installation locale

### 1️⃣ Cloner le projet

```bash
git clone https://gitlab.univ-artois.fr/votre-projet.git
cd projet_sae_s5
```

### 2️⃣ Installer les dépendances

````bash
./install.bat  # Sous Windows
./install.sh  # Sous Linux/Mac
````

### 🐳 Déploiement Docker

Un déploiement complet (frontend + backend) est fourni via Docker Compose.

```bash
docker-compose up
```

- Frontend : http://localhost
- Backend API : http://localhost:5005


## 🤖 Technologies utilisées

| Composant              | Technologie                              |
|------------------------|------------------------------------------|
| 🧩 Backend             | Flask (Python)                           |
| 🎨 Génération IA       | Stable Diffusion, LCM, AnimateDiff, LoRA |
| 🧠 Prompt Engineering  | Microsoft Phi-3 Mini 4K Instruct         |
| 🗃️ Cache              | DiskCache                                |
| 🌐 Frontend            | HTML / CSS / JS + Nginx                  |
| 🐳 Déploiement         | Docker & Docker Compose                  |
| ⚡ CI/CD               | GitLab + Kaniko + Nomad                  |

## 🚀 Pipeline CI/CD

Le projet est automatisé via un pipeline GitLab CI/CD :

- Build des images Docker (frontend et backend) via Kaniko

- Push sur le registre reg.chez-wam.info

- Déploiement automatisé sur Nomad
