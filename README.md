# SnakeLearningV0.3.1post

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
