# Studytracks: Animation des chansons pédagogiques

* Etudiant 1 [todo@ens.univ-artois.fr](mailto:todo@ens.univ-artois.fr)
* Etudiant 2 [todo@univ-artois.fr](mailto:todo@ens.univ-artois.fr)
* Etudiant 3 [todo@univ-artois.fr](mailto:todo@ens.univ-artois.fr)


## Description

Dans ce projet, on vous demande de générer un video/animation à partir d'une chanson pédagogique de Studytracks. Vous allez vous baser sur les TP précédents pour faire cette tâche.

## Data

2 chansons en format mp4 sont fournies dans le dosser `in`. Il est préférable d'utiliser leurs versions courtes pour le dévéloppement du projet.

https://studytracks.fr
- https://studytracks.fr/wp-content/uploads/2022/09/NAPOLEON_1er.mp4
- https://studytracks.fr/wp-content/uploads/2022/09/Le-brésil.mp4

## Tâches à réaliser

Les tâches sont décrites [ici](https://docs.google.com/document/d/1V-sZJSS8pqvRogIQ3hQXMIvxJNwvb0Low2rXHLCxv58/edit?usp=sharing).




## Structure du projet

* Dossier `in`: Il contient quelques vidéos, à partir desquels la tâche sera effectuée.

* Dossier `out`: Il contient les résultats que produit le fichier `src/main.py`

* Dossier `lib`: Il contient une partie du code source du projet [`fastsdcpu`](https://github.com/rupeshs/fastsdcpu).
* Dossier `src`: 
  * Dossier `components`: Il contient le code principale du projet. Le code de chaque nouvelle fonctionnalité sera ajouté ici.
  * Dossier `test`: Il contient trois scripts python pour tester les pipelines `text2img`, `img2img` et `inpainting` en se basant sur le code du projet `fastsdcpu `.



## Installation

* Install Python (tested with Python 3.10.18)

* Install Python dependencies using the following command:

  ```
  pip install -r requirements.txt

  ```

* Il faut installer également `ffmpeg` dans le système, comme indiqué ici: https://pypi.org/project/openai-whisper/

* Télécharger le projet depuis Moodle.

* Mettre à jour la variable `PROJECT_PATH` dans le fichier `src/user_consts.py` pour indique le chemin vers le projet dans votre local (e.g. `/home/USER/code`).

* Finalement, add the main folder absolute path into `PYTHONPATH`:

  ```
  export PYTHONPATH="$PWD"

  ```


## Execution ?

* Go to the main folder (e.g. `/home/USER/Studytracks `).

* Run the file `src/main.py`.


