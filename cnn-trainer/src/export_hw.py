"""Export the trained QuantMNIST as integer parameters for the accelerator.

Builds an integer-only model (what the hardware computes), checks it against
Brevitas on the MNIST test set, and writes the ROMs and test vectors to hw/mem,
hw/rtl/cnn_cfg_pkg.sv, and the board driver's data to hw/pynq.

Usage (from cnn-trainer/): python src/export_hw.py [--pe 16,16,8,8] [--num-tv 10]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from utils import load_model

ACC_W = 20  # cnn_pkg::ACC_W
ACC_MIN, ACC_MAX = -(1 << (ACC_W - 1)), (1 << (ACC_W - 1)) - 1
N_THR = 15
CONV_LAYERS = [(1, 2, 3), (4, 5, 6), (8, 9, 10), (11, 12, 13)]  # (conv, bn, relu) in model.net
TAPS = {"in": 0, "l1": 3, "l2": 7, "l3": 10, "l4": 14}           # stored outputs in model.net
HW = Path(__file__).resolve().parents[2] / "hw"


def act_scale(module):
    return float(module.act_quant.scale().detach())


def quant_weight(layer):
    qw = layer.quant_weight()
    assert qw.scale.numel() == 1 and not qw.zero_point.any()
    return qw.int().detach().to(torch.int64).numpy(), float(qw.scale)


def fold_thresholds(bn, s_acc, s_out):
    """BatchNorm + 4-bit ReLU -> thresholds: output >= k exactly when acc >= thr[k - 1].

    z = a*acc + b and the ReLU gives round(z / s_out), so output >= k when
    acc >= ceil(((k - 0.5)*s_out - b) / a). Channels with a < 0 are flipped
    (weights negated) so a > 0 everywhere.
    """
    gamma, beta, mean, var = (t.detach().double().numpy()
                              for t in (bn.weight, bn.bias, bn.running_mean, bn.running_var))
    inv = gamma / np.sqrt(var + bn.eps)
    a, b = s_acc * inv, beta - mean * inv
    k = np.arange(1, N_THR + 1, dtype=np.float64)
    thr = np.ceil(((k - 0.5) * s_out - b[:, None]) / np.abs(a)[:, None])
    return np.clip(thr, ACC_MIN, ACC_MAX).astype(np.int64), a < 0


def extract_params(model):
    net = model.net
    s_prev = s_in = act_scale(net[0])
    convs = []
    for conv_i, bn_i, relu_i in CONV_LAYERS:
        w, s_w = quant_weight(net[conv_i])
        s_out = act_scale(net[relu_i])
        thr, flip = fold_thresholds(net[bn_i], s_prev * s_w, s_out)
        convs.append({"w": np.where(flip[:, None, None, None], -w, w), "thr": thr, "s_out": s_out})
        s_prev = s_out
    fc_w, s_wfc = quant_weight(net[16])
    return {"s_in": s_in, "conv": convs, "fc_w": fc_w, "fc_scale": s_prev * s_wfc}


def quantize_input(x, s_in):
    """[0, 1] images -> int8 like the Brevitas input layer."""
    return torch.clamp(torch.round(x / torch.tensor(s_in, dtype=torch.float32)), -128, 127).to(torch.int64)


def int_forward(x_int, params):
    """Integer-only network; returns every tensor the hardware stores."""
    out = {"in": x_int}
    h = x_int
    for i, layer in enumerate(params["conv"]):
        acc = F.conv2d(h.double(), torch.from_numpy(layer["w"]).double()).round().to(torch.int64)
        assert acc.abs().max() <= ACC_MAX, f"conv{i + 1} overflows {ACC_W} bits"
        t = torch.from_numpy(layer["thr"])
        h = sum((acc >= t[:, k].view(1, -1, 1, 1)).to(torch.int64) for k in range(N_THR))
        if i % 2:
            h = F.max_pool2d(h.double(), 2).to(torch.int64)
        out[f"l{i + 1}"] = h
    scores = (h.flatten(1).double() @ torch.from_numpy(params["fc_w"]).double().T).round().to(torch.int64)
    assert scores.abs().max() <= ACC_MAX, f"fc overflows {ACC_W} bits"
    out["scores"], out["pred"] = scores, scores.argmax(dim=1)
    return out


def verify(model, params, images, labels, batch=1000):
    """Compare the integer model with Brevitas layer by layer; return the integer predictions."""
    net = model.net
    scales = [params["s_in"]] + [c["s_out"] for c in params["conv"]]
    captured = {}
    hooks = [net[i].register_forward_hook(lambda m, x, y, n=n: captured.__setitem__(n, y))
             for n, i in TAPS.items()]
    diff = dict.fromkeys(TAPS, 0)
    float_preds, int_preds = [], []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            x = images[start:start + batch]
            float_preds.append(model(x).argmax(dim=1))
            res = int_forward(quantize_input(x, params["s_in"]), params)
            int_preds.append(res["pred"])
            for (n, s) in zip(TAPS, scales):
                diff[n] += (torch.round(captured[n] / s).to(torch.int64) != res[n]).sum().item()
    for h in hooks:
        h.remove()

    float_preds, int_preds = torch.cat(float_preds), torch.cat(int_preds)
    print("Values that differ from Brevitas: " + ", ".join(f"{n} {d}" for n, d in diff.items()))
    print(f"Brevitas accuracy:      {(float_preds == labels).float().mean():.4%}")
    print(f"Integer-model accuracy: {(int_preds == labels).float().mean():.4%}")
    print(f"Prediction agreement:   {(float_preds == int_preds).float().mean():.4%}")
    return int_preds


def pack(values, bits):
    """Pack integers into one word, element 0 in the low bits (two's complement)."""
    mask = (1 << bits) - 1
    return sum((int(v) & mask) << (i * bits) for i, v in enumerate(values))


def write_mem(path, words, width):
    path.write_text("".join(f"{w:0{(width + 3) // 4}x}\n" for w in words))


def fmap_words(fmap):
    """(C, H, W) activations -> one word per pixel, raster order."""
    _, h, w = fmap.shape
    return [pack(fmap[:, y, x].tolist(), 4) for y in range(h) for x in range(w)]


def write_roms(mem_dir, params, pe):
    """Layouts as conv_layer.sv and fc_layer.sv read them."""
    for n, (layer, p) in enumerate(zip(params["conv"], pe), 1):
        w = layer["w"]
        oc, ic = w.shape[:2]
        assert oc % p == 0, f"conv{n}: PE={p} must divide OC={oc}"
        words = [pack([w[f * p + j, i, ky, kx] for j in range(p) for i in range(ic)], 4)
                 for f in range(oc // p) for ky in range(3) for kx in range(3)]
        write_mem(mem_dir / f"conv{n}_w.mem", words, p * ic * 4)
        write_mem(mem_dir / f"conv{n}_t.mem", [int(t) & ((1 << ACC_W) - 1) for t in layer["thr"].flat], ACC_W)
    fc_w, npix, ch = params["fc_w"], 16, 32  # word j*16 + p holds W[j, c*16 + p] for every c
    words = [pack([fc_w[j, c * npix + p] for c in range(ch)], 4) for j in range(len(fc_w)) for p in range(npix)]
    write_mem(mem_dir / "fc_w.mem", words, ch * 4)


def write_test_vectors(tv_dir, res, n):
    tv_dir.mkdir(parents=True, exist_ok=True)
    for old in tv_dir.glob("img*_*.mem"):
        old.unlink()
    for i in range(n):
        write_mem(tv_dir / f"img{i}_in.mem", [int(v) & 0xFF for v in res["in"][i, 0].flatten()], 8)
        for layer in ("l1", "l2", "l3", "l4"):
            fmap = res[layer][i]
            write_mem(tv_dir / f"img{i}_{layer}.mem", fmap_words(fmap), fmap.shape[0] * 4)
        out = [int(s) & 0xFFFFFFFF for s in res["scores"][i]] + [int(res["pred"][i])]
        write_mem(tv_dir / f"img{i}_out.mem", out, 32)


def write_cfg_pkg(path, pe, num_tv):
    path.write_text(
        "// generated by cnn-trainer/src/export_hw.py, do not edit\n"
        "// the rom layout in hw/mem depends on these pe values, so change them by\n"
        "// rerunning the export with --pe\n"
        "package cnn_cfg_pkg;\n"
        + "".join(f"  localparam int PE_CONV{i + 1} = {p};\n" for i, p in enumerate(pe))
        + f"  localparam int NUM_TV   = {num_tv};  // number of test vectors in hw/mem/tv\n"
        "endpackage\n"
    )


def write_pynq_assets(pynq_dir, params, images_u8, labels, preds):
    pynq_dir.mkdir(parents=True, exist_ok=True)
    pixels = torch.arange(256, dtype=torch.float32).div(255).view(1, 1, 16, 16)
    (pynq_dir / "model_params.json").write_text(json.dumps({
        "input_scale": params["s_in"],
        "input_lut": quantize_input(pixels, params["s_in"]).flatten().tolist(),
        "logit_scale": params["fc_scale"],
    }, indent=1))
    np.savez_compressed(pynq_dir / "test_images.npz", images=images_u8, labels=labels, expected_pred=preds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="model_state.pt")
    parser.add_argument("--pe", default="16,16,8,8", help="output channels in parallel for conv1..conv4")
    parser.add_argument("--num-tv", type=int, default=10, help="test-vector images for the testbenches")
    parser.add_argument("--num-board", type=int, default=1000, help="test images saved for the board")
    args = parser.parse_args()
    pe = [int(p) for p in args.pe.split(",")]
    assert len(pe) == 4

    model = load_model(args.model, torch.device("cpu"))
    params = extract_params(model)
    test = datasets.MNIST("data", train=False, download=True)
    images, labels = test.data.unsqueeze(1).float().div(255), test.targets
    int_preds = verify(model, params, images, labels)

    mem_dir = HW / "mem"
    mem_dir.mkdir(parents=True, exist_ok=True)
    write_roms(mem_dir, params, pe)
    with torch.no_grad():
        res = int_forward(quantize_input(images[:args.num_tv], params["s_in"]), params)
    write_test_vectors(mem_dir / "tv", res, args.num_tv)
    write_cfg_pkg(HW / "rtl" / "cnn_cfg_pkg.sv", pe, args.num_tv)
    nb = args.num_board
    write_pynq_assets(HW / "pynq", params, test.data[:nb].numpy(), labels[:nb].numpy(), int_preds[:nb].numpy())
    print(f"Wrote ROMs and {args.num_tv} test vectors to {mem_dir}, PE = {pe}")


if __name__ == "__main__":
    main()
