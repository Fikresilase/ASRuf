"""Install the inference weights in the shared, persistent models volume."""
from pathlib import Path
import os

ROOT = Path(os.environ.get("HF_HOME", "/models")) / "audio"


def download():
    from huggingface_hub import hf_hub_download, snapshot_download
    from fast_dpdfnet import optimize_t1_onnx

    ROOT.mkdir(parents=True, exist_ok=True)
    graph = ROOT / "fast-t1-v1.onnx"
    if not graph.exists():
        base = hf_hub_download("Ceva-IP/DPDFNet", "onnx/baseline.onnx",
                               revision="dd6818d00f50c836fed43a6243ebe49116de5964")
        temp = graph.with_suffix(".tmp.onnx")
        optimize_t1_onnx(base, temp)
        temp.replace(graph)
    snapshot_download("YatharthS/LavaSR", revision="b98dc8be472da45ab7b6346ad7997e1dfeb5911d",
                      allow_patterns=["enhancer_v2/*"], local_dir=ROOT / "lava")
    hf_hub_download("JorisCos/ConvTasNet_Libri2Mix_sepclean_16k", "pytorch_model.bin",
                    revision="e1ef95ab7a037950f3a606b9a56760cf94701d3d", local_dir=ROOT / "tasnet")
    hf_hub_download("Wespeaker/wespeaker-voxceleb-campplus-LM", "avg_model.pt",
                    revision="c5e01c6fcffcce160861e7e79782828320192b5c", local_dir=ROOT / "campplus")


if __name__ == "__main__":
    download()
