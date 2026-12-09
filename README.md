# SnakeLearning

This repository corresponds to the development of learning based policies for snake navigation. For details, review the paper: 
Zhang, X., Albazroun, A., Wang, T., ... Gazzola, M. (2026). Soft snakes in complex three-dimensional environments: A computational framework for bio-inspired learning and navigation. Advanced Science.

## What's included

- Code to reproduce the learning and testing results in the paper.
- 3D models used in the paper.
- Dataset with all the policies mentioned in the paper.

## Prerequisites

- **[POV-Ray](https://www.povray.org/)** — some scripts generate POV-Ray scene scripts and shells out to the `povray` binary to render them, so it must be installed separately and available on your `PATH`.
  - Debian/Ubuntu: `sudo apt install povray`
  - macOS: `brew install povray`
  - Windows: download an installer from the [POV-Ray downloads page](http://www.povray.org/download/)

  > Any POV-Ray 3.6+ install works.

- **[FFmpeg](https://ffmpeg.org/)** — after rendering per-frame PNGs, `ffmpeg` is used to stitch them into a video, so it also needs to be on your `PATH`.
  - Debian/Ubuntu: `sudo apt install ffmpeg`
  - macOS: `brew install ffmpeg`
  - Windows: download a build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) or [ffmpeg.org/download.html](https://ffmpeg.org/download.html) and add the `bin` folder to your `PATH`

## To Setup environment

```
conda create -n "SnakeLearning" python=3.10
conda activate SnakeLearning
pip install -r requirements.txt
```

## To run learning in terminal

```
python logging_bio_args_parallel.py --lift_bounds LIFT_BOUNDS [LIFT_BOUNDS ...] --phase_bounds PHASE_BOUNDS [PHASE_BOUNDS ...] --batch_size BATCH_SIZE --case CASE --num_cpu NUM_CPU [--isotropic] [--an-isotropic]
```

### For example, case 1, lift bounds (0.0,1.0), phase bounds (0.0,1.0), num_cpus 1, isotropic, batch_size 16384

```
python logging_bio_args_parallel.py --lift_bounds 0.0 1.0 --phase_bounds 0.0 1.0 --case 1 --num_cpu 1 --isotropic --batch_size 16384
```

## Notes
Due to the complexity of the mesh contact code, the contact results may vary slightly based on which machine the code is ran on due to differences in handling floating-point operations.

## Models used in this study

[1] UsefulStuff, *Sand*, [Sketchfab](https://sketchfab.com/3d-models/sand-4b402daf74fd4cdaac574bf1a01e2227), 2022. Licensed under the [Creative Commons Attribution 4.0 International License](http://creativecommons.org/licenses/by/4.0/).

[2] B. Scans, *Cracked asphalt with gravel low poly - free*, [Sketchfab](https://sketchfab.com/3d-models/cracked-asphalt-with-gravel-low-poly-free-13cd8e2f9e3245749980e46d58b6db8c), 2023. Licensed under the [Creative Commons Attribution 4.0 International License](http://creativecommons.org/licenses/by/4.0/).

[3] J. Alander, *Gravel, mud and some dirt...*, [Sketchfab](https://skfb.ly/oDAJ9), 2023. Licensed under the [Creative Commons Attribution 4.0 International License](http://creativecommons.org/licenses/by/4.0/).

[4] D. V. Madrid, *Mars landscape*, [Sketchfab](https://sketchfab.com/3d-models/mars-landscape-83f6f32b0a694f939cd16bf04f5565ef), 2021. Licensed under the [Creative Commons Attribution 4.0 International License](http://creativecommons.org/licenses/by/4.0/).
