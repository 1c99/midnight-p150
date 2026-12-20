# Licences

| item | source | licence | in git |
|---|---|---|---|
| This repository's code | written here; parts copied from `ports/h-optimus-0-p150` and, through it, `ports/rad-dino-p150` (attributed per file) | Apache-2.0 | yes |
| tt-metal patterns | tt-metal v0.81.0-rc1 `models/experimental/depth_anything_v2/tt/model_def.py` | Apache-2.0 | no (pattern only) |
| Midnight-12k weights | `kaiko-ai/midnight` @ `adc6b15679c981cce6f9b018bbad09d16eeeda9f`, `model.safetensors` (sha256 `52c14f20...0c72ca1`), not gated | MIT | no |
| Midnight-12k config | `code/tt_midnight/reference/config_adc6b156.json`; cite Karasikov et al. 2025, arXiv:2504.05186 | MIT | yes |
| Midnight-12k model card copy | `refs/upstream/hf_README_adc6b156.md` | MIT | development repository only (not in the public release or the Hugging Face package) |
| transformers | 5.12.1 (`Dinov2Model`, the fp32 reference) | Apache-2.0 | no (dependency) |
| Whole-slide image | openslide-testdata `Aperio/CMU-1.svs`, sha256 `00a3d544...eb30` (equals the openslide index) | CC0-1.0 | no (`data/wsi/`) |
| Sample tiles | `code/tt_midnight/samples/cmu1_t{0,1,2}.png`, cut from CMU-1.svs | CC0-1.0 | yes (about 110 kB each) |
| Tile dataset | NCT-CRC-HE CRC-VAL-HE-7K (Kather, Halama, Marx 2018, Zenodo 10.5281/zenodo.1214456), HF mirror `1aurent/NCT-CRC-HE` @ `97765ecb14bf11ce7bb8779a1097d187844a67cb` | CC-BY-4.0; cite Kather et al. 2018 | no (`data/nct/`) |
