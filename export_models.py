import sys
from pathlib import Path

sys.path.insert(0, str(Path(".build-deps").resolve()))
import numpy as np
import onnx
import spandrel
import torch

source = Path("../research/denoiser")
target = Path(sys.argv[1])
target.mkdir(parents=True, exist_ok=True)


def export(name, weights, channels, size, dynamic=False):
    model = spandrel.ModelLoader().load_from_file(str(source / weights)).model.eval()
    axes = (
        {"image": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}} if dynamic else None
    )
    with torch.no_grad():
        torch.onnx.export(
            model,
            torch.zeros(1, channels, size, size),
            target / (name + ".onnx"),
            input_names=["image"],
            output_names=["output"],
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False,
        )


export("drunet", "drunet_color.pth", 4, 512)
export("anime", "models/2x-AnimeSharpV4_RCAN.safetensors", 3, 64, True)


# The source RCAN weights are mostly half precision. Store only losslessly
# representable constants as FP16, expanding them before any computation.
path = target / "anime.onnx"
graph_model = onnx.load(path)
casts = []
for tensor in graph_model.graph.initializer:
    if tensor.data_type != onnx.TensorProto.FLOAT:
        continue
    values = onnx.numpy_helper.to_array(tensor)
    packed = values.astype(np.float16)
    if packed.astype(np.float32).tobytes() != values.tobytes():
        continue
    name = tensor.name
    tensor.CopyFrom(onnx.numpy_helper.from_array(packed, name + "_packed"))
    casts.append(
        onnx.helper.make_node("Cast", [tensor.name], [name], to=onnx.TensorProto.FLOAT)
    )
nodes = list(graph_model.graph.node)
del graph_model.graph.node[:]
graph_model.graph.node.extend(casts + nodes)
onnx.checker.check_model(graph_model)
onnx.save(graph_model, path)
