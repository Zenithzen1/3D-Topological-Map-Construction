# Sat-MVSF

A working implementation of Sat-MVSF for 3D reconstruction from multi-view stereo satellite imagery. Based on Gao et al. (ISPRS J. 2023).

The pipeline covers the whole thing end to end. Pair selection. Bundle adjustment with affine RPC bias correction. Tau-percent radiometric stretching. Block-wise patch cropping. A three-stage coarse-to-fine cost volume with RPC warping. ConvGRU regularisation. Geometric consistency checking. DSM fusion.

## Setup

```
pip install -r requirements.txt
```

GDAL and rasterio are optional. The code falls back to `tifffile` plus a hand-rolled RPC parser if you don't have them. Install them anyway if you can. Things go smoother.

PyTorch is needed for anything that touches the network. A GPU helps. CPU works for inference though it's slow.

## Quick start

Run just the preprocessing:
```
python preprocess_pipeline.py --config preprocess_config.yaml
```

Full pipeline (preprocess + inference + postprocess):
```
python sat_mvsf_pipeline.py --config pipeline_config.yaml
```

Already preprocessed? Skip ahead:
```
python sat_mvsf_pipeline.py --config pipeline_config.yaml --skip-preprocess
```

Train Sat-MVSNet on WHU-TLC:
```
python train.py
```

Predict a DSM from a checkpoint:
```
python predict_dsm.py --checkpoint ./checkpoints/epoch002.pt
```

Three-scene folder. No WHU-TLC layout required:
```
python run.py --root ./3ima
```

External data (your own images plus RPC sidecars):
```
python predict_external.py --image-dir ./my_scenes --checkpoint ./checkpoints/epoch002.pt
```

## Layout

Entry points:

- `sat_mvsf_pipeline.py` runs everything from raw images to DSM. Reads `pipeline_config.yaml`.
- `preprocess_pipeline.py` is preprocessing only (Section 3.1 of the paper).
- `train.py` trains the network on WHU-TLC.
- `run.py` does inference on a folder of three scenes.
- `predict_dsm.py` / `predict_external.py` are the two inference variants for WHU-TLC vs your own data.

Library modules:

- `rpc_utils.py` `rpc_warping.py` handle all the RPC math.
- `feature_extraction.py` `cost_volume.py` `regression.py` `regularization.py` `self_refinement.py` make up the network.
- `postprocessing.py` does the geometric consistency check plus DSM fusion.
- `whu_tlc.py` is the dataset loader.
- `dsm_to_mesh.py` turns a DSM into an OBJ or PLY mesh.
- `io_utils.py` `config.py` are the boring glue.

## Data

The default dataset is WHU-TLC. Loader lives in `whu_tlc.py`. One folder per scene. Inside each folder you want a `.tif` panchromatic image plus an RPC sidecar (`_rpc.txt` or `.rpc` or `.rpb`).

For your own data the layout is similar. Put each view in its own subfolder under a root directory. Each subfolder needs the image plus its RPC file. `run.py` picks the biggest `.tif` per folder so thumbnails get ignored automatically.

If you don't have `_rpc.txt` files lying around the parser tries the geotiff metadata first.

## Configuration

Everything is YAML. `pipeline_config.yaml` is the full set of knobs for the end-to-end run. `preprocess_config.yaml` is the smaller version with just the preprocessing parameters. Edit either one in place. Defaults follow the paper.

## Reference

Gao, J. Liu, J. Ji, S. 2023. A general deep learning based framework for 3D reconstruction from multi-view stereo satellite images. *ISPRS Journal of Photogrammetry and Remote Sensing* 195: 446-461.
