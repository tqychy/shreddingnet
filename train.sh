# art_2192
CUDA_VISIBLE_DEVICES="0" python train.py --config_path ./config/art_2192/pairing.yaml
CUDA_VISIBLE_DEVICES="0" python train.py --config_path ./config/art_2192/matching.yaml
CUDA_VISIBLE_DEVICES="0" python train.py --config_path ./config/art_2192/classify.yaml

# pex_2000
CUDA_VISIBLE_DEVICES="0" python train.py --config_path ./config/pex_2000/pairing.yaml
CUDA_VISIBLE_DEVICES="0" python train.py --config_path ./config/pex_2000/matching.yaml
CUDA_VISIBLE_DEVICES="0" python train.py --config_path ./config/pex_2000/classify.yaml