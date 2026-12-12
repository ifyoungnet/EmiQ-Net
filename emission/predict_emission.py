import argparse
import json
import os
from pathlib import Path

import pandas as pd
import paddle

from pahelix.model_zoo.gem_model import GeoGNNModel
from src.featurizer import DownstreamCollateFn, DownstreamTransformFn
from src.model import DownstreamModel
from train_emission import _copy_fusion_options_to_model_config, _make_branch_encoder_config


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT.parent / "demo/emission_demo/raw/emission_demo.csv")
    parser.add_argument("--simg", type=Path, default=ROOT.parent / "demo/simg.pkl")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/model.pdparams")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "demo/emission_output/predictions.csv")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    os.environ["SIMG_PKL_PATH"] = str(args.simg.resolve())
    transform = DownstreamTransformFn(is_inference=True)
    features = []
    for row in data[["smiles", "solvent_smiles"]].to_dict("records"):
        item = transform(row)
        if item is None or "simg_x" not in item:
            raise ValueError(f"Missing molecular or SIMG graph: {row['smiles']}")
        features.append(item)

    with open(ROOT / "configs/geognn_l8.json", encoding="utf-8") as file:
        encoder_config = json.load(file)
    with open(ROOT / "configs/down_mlp2.json", encoding="utf-8") as file:
        model_config = json.load(file)
    _copy_fusion_options_to_model_config(encoder_config, model_config)
    model_config.update(task_type="regr", num_tasks=1)
    paddle.set_device("gpu:0" if paddle.is_compiled_with_cuda() else "cpu")
    solute = GeoGNNModel(_make_branch_encoder_config(encoder_config, "solute"))
    solvent = GeoGNNModel(_make_branch_encoder_config(encoder_config, "solvent"))
    model = DownstreamModel(model_config, solute, solvent)
    state = paddle.load(str(args.weights))
    if state.keys() != model.state_dict().keys():
        raise ValueError("Checkpoint keys do not match the model configuration")
    model.set_state_dict(state)
    model.eval()

    collate = DownstreamCollateFn(
        encoder_config["atom_names"], encoder_config["bond_names"],
        encoder_config["bond_float_names"], encoder_config["bond_angle_float_names"],
        task_type="regr", is_inference=True, train_mode=False,
    )
    predictions = []
    with paddle.no_grad():
        for start in range(0, len(features), 16):
            graphs = collate(features[start:start + 16])
            predictions.extend(model(*(graph.tensor() for graph in graphs)).numpy().reshape(-1).tolist())

    data["predicted_emission_nm"] = predictions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
