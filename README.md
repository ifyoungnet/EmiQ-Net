# EmiQ-Net

Code for three regression tasks: emission wavelength, photoluminescence quantum yield (PLQY), and VIKOR-derived score. Each task has its own training script and configuration. The `pahelix` modules required by each script are included locally; SIMG graph generation is provided in [`simg_graph/`](simg_graph/README.md).

## Installation

The recorded environment used Linux x86-64, Python 3.8, and `paddlepaddle-gpu==2.6.2.post117` (CUDA 11.7). Install a compatible GPU build using the [PaddlePaddle installation guide](https://www.paddlepaddle.org.cn/documentation/docs/en/install/pip/frompip_en.html), then run:

```bash
python -m pip install -r requirements.txt
```

For SIMG graph generation, use a separate environment and follow the [SIMG installation and usage instructions](simg_graph/README.md).

## Data

| Task | Example CSV | Target column | Records |
| --- | --- | --- | ---: |
| Emission | `demo/emission_demo/raw/emission_demo.csv` | `emission_nm` (nm) | 96 |
| PLQY | `demo/plqy_demo/raw/plqy_demo.csv` | `plqy` (fraction) | 96 |
| VIKOR | `demo/vikor_demo/raw/vikor_demo.csv` | `vikor_score` | 96 |

The examples contain records from the author's data, not the complete study datasets. 

## Run the examples

Run each block from the repository root after installation. The one-epoch runs check the data and training paths.

Emission:

```bash
cd emission
python train_emission.py --task=data --num_workers=1 --dataset_name=emission_demo --data_path=../demo/emission_demo --cached_data_path=../demo/emission_cache --compound_encoder_config=configs/geognn_l8.json --model_config=configs/down_mlp2.json
python train_emission.py --task=train --num_workers=1 --dataset_name=emission_demo --data_path=../demo/emission_demo --cached_data_path=../demo/emission_cache --split_type=random --model_dir=../demo/emission_output --batch_size=32 --max_epoch=1 --compound_encoder_config=configs/geognn_l8.json --model_config=configs/down_mlp2.json
```

PLQY:

```bash
cd plqy
python train_plqy.py --task=data --num_workers=1 --dataset_name=plqy_demo --data_path=../demo/plqy_demo --cached_data_path=../demo/plqy_cache --compound_encoder_config=configs/geognn_l8.json --model_config=configs/down_mlp2.json
python train_plqy.py --task=train --num_workers=1 --dataset_name=plqy_demo --data_path=../demo/plqy_demo --cached_data_path=../demo/plqy_cache --split_type=random --model_dir=../demo/plqy_output --batch_size=32 --max_epoch=1 --compound_encoder_config=configs/geognn_l8.json --model_config=configs/down_mlp2.json
```

VIKOR:

```bash
cd vikor
python train_vikor.py --task=data --num_workers=1 --dataset_name=vikor_demo --data_path=../demo/vikor_demo --cached_data_path=../demo/vikor_cache --compound_encoder_config=configs/geognn_l8.json --model_config=configs/down_mlp2.json
python train_vikor.py --task=train --num_workers=1 --dataset_name=vikor_demo --data_path=../demo/vikor_demo --cached_data_path=../demo/vikor_cache --split_type=random --model_dir=../demo/vikor_output --batch_size=32 --max_epoch=1 --compound_encoder_config=configs/geognn_l8.json --model_config=configs/down_mlp2.json
```

## Predict with saved models

From each task directory, run the corresponding command:

```bash
cd emission
python predict_emission.py
```

```bash
cd plqy
python predict_plqy.py
```

```bash
cd vikor
python predict_vikor.py
```

The commands read the example CSV and SIMG graphs and write predictions to `demo/<task>_output/predictions.csv`. The weights are in each task's `weights/model.pdparams`.


## Citation

- Fang, X. et al. Geometry-enhanced molecular representation learning for property prediction. *Nature Machine Intelligence* **4**, 127-134 (2022). https://doi.org/10.1038/s42256-021-00438-4
- Boiko, D. A. et al. Advancing molecular machine learning representations with stereoelectronics-infused molecular graphs. *Nature Machine Intelligence* **7**, 771-781 (2025). https://doi.org/10.1038/s42256-025-01031-9
