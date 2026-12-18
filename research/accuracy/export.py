"""Export the best validation checkpoint and check CPU parity on all 480 crops."""
from hashlib import sha256
import json
import sys
import onnx
import onnxruntime as ort
import numpy as np
import torch

from .train import ROOT, network


def main():
    torch.set_num_threads(2)
    suffix = "-motion" if "--motion" in sys.argv else "-invalid" if "--invalid" in sys.argv else "-aug" if "--aug" in sys.argv else ""
    filename = "last.pt" if suffix in ("-motion","-invalid") else "best.pt"
    src = ROOT/f"gru{suffix}/{filename}"
    state = torch.load(src,map_location="cpu",weights_only=True)
    model = network(suffix in ("-motion","-invalid"))
    model.load_state_dict(state["model"])
    model.eval()
    out = ROOT/f"compact-gru{suffix}.onnx"
    torch.onnx.export(model,torch.zeros(1,1,40,192),out,input_names=["image"],output_names=["logits"],
                      opset_version=18,dynamo=False)
    onnx.checker.check_model(str(out))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(out),opts,providers=["CPUExecutionProvider"])
    difference = 0.
    with torch.inference_mode():
        for layout in ("1","1A"):
            for image in np.load(ROOT/f"validation-{layout}.npz")["images"]:
                x = image[None].astype(np.float32)/127.5-1
                torch_logits = model(torch.from_numpy(x)).numpy()
                actual = runtime.run(None,{"image":x})[0]
                np.testing.assert_allclose(actual,torch_logits,atol=.0001,rtol=.0001)
                np.testing.assert_array_equal(actual.argmax(-1),torch_logits.argmax(-1))
                difference = max(difference,float(abs(torch_logits-actual).max()))
    print(json.dumps(dict(epoch=state["epoch"],validation_raw_exact=state["validation_raw_exact"],
                          torch=torch.__version__,onnxruntime=ort.__version__,max_abs=difference,
                          checkpoint=sha256(src.read_bytes()).hexdigest(),onnx=sha256(out.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
