"""Export the trained QuantMNIST to integer parameters for the SystemVerilog accelerator.

Builds an integer-only model of the network (the exact computation the hardware
performs), checks it against the Brevitas model on the MNIST test set, and
writes:

  hw/mem/conv{1..4}_w.mem, conv{1..4}_t.mem, fc_w.mem   ROM contents
  hw/mem/tv/img{n}_*.mem                                test vectors per layer
  hw/rtl/cnn_cfg_pkg.sv                                 PE settings used for the ROM layout
  hw/pynq/model_params.json, hw/pynq/test_images.npz    data for the board driver

Usage (from cnn-trainer/):
  python src/export_hw.py [--pe 16,16,8,8] [--num-tv 10]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets
from torchvision.transforms import ToTensor

from model import QuantMNIST
from utils import load_model

ACC_W = 20                     # must match cnn_pkg::ACC_W
ACC_MIN, ACC_MAX = -(1 << (ACC_W - 1)), (1 << (ACC_W - 1)) - 1
N_THR = 15                     # 4-bit activations -> 15 thresholds

# (conv module index, BatchNorm index, QuantReLU index) in QuantMNIST.net
CONV_LAYERS = [(1, 2, 3), (4, 5, 6), (8, 9, 10), (11, 12, 13)]
FC_INDEX = 16

REPO = Path(__file__).resolve().parents[2]
HW = REPO / "hw"


# --------------------------------------------------------------------------- extraction

def act_scale(module):
    """Per-tensor scale of a Brevitas activation layer (QuantIdentity / QuantReLU)."""
    return float(module.act_quant.scale().detach())


def quant_weight(conv):
    """Integer weights and per-tensor scale of a Brevitas QuantConv2d / QuantLinear."""
    qw = conv.quant_weight()
    assert qw.scale.numel() == 1, "expected per-tensor weight scale"
    assert float(qw.zero_point.abs().max()) == 0.0
    return qw.int().detach().to(torch.int64).numpy(), float(qw.scale)


def fold_thresholds(bn, s_acc, s_out):
    """Fold BatchNorm and a 4-bit QuantReLU into integer thresholds.

    For output channel c, z = a*acc + b with a = s_acc*gamma/sqrt(var+eps) and
    b = beta - gamma*mean/sqrt(var+eps). The ReLU output q = clamp(round(z/s_out), 0, 15)
    is >= k exactly when z >= (k - 0.5)*s_out, i.e. (for a > 0) when
    acc >= ceil(((k - 0.5)*s_out - b) / a). Channels with a < 0 are handled by
    negating their weights (flip), which negates acc and a.

    Returns (thresholds int64 [OC, 15], flip bool [OC]).
    """
    gamma = bn.weight.detach().double().numpy()
    beta = bn.bias.detach().double().numpy()
    mean = bn.running_mean.detach().double().numpy()
    var = bn.running_var.detach().double().numpy()
    inv = gamma / np.sqrt(var + bn.eps)
    a = s_acc * inv
    b = beta - mean * inv

    flip = a < 0
    a_abs = np.abs(a)
    k = np.arange(1, N_THR + 1, dtype=np.float64)
    thr = np.empty((len(a), N_THR), dtype=np.int64)
    for c in range(len(a)):
        if a_abs[c] == 0.0:            # constant output: pass all or no thresholds
            q = min(max(round(b[c] / s_out), 0), N_THR)
            thr[c] = np.where(k <= q, ACC_MIN, ACC_MAX)
        else:
            t = np.ceil(((k - 0.5) * s_out - b[c]) / a_abs[c])
            thr[c] = np.clip(t, ACC_MIN, ACC_MAX).astype(np.int64)
    return thr, flip


def extract_params(model):
    """Return the integer parameters of the whole network as a dict."""
    net = model.net
    s_in = act_scale(net[0])
    params = {"s_in": s_in, "conv": []}

    s_prev = s_in
    for conv_i, bn_i, relu_i in CONV_LAYERS:
        w_int, s_w = quant_weight(net[conv_i])
        s_out = act_scale(net[relu_i])
        thr, flip = fold_thresholds(net[bn_i], s_prev * s_w, s_out)
        w_int = np.where(flip[:, None, None, None], -w_int, w_int)
        params["conv"].append({"w": w_int, "thr": thr, "s_out": s_out})
        s_prev = s_out

    w_fc, s_wfc = quant_weight(net[FC_INDEX])
    params["fc_w"] = w_fc
    params["fc_scale"] = s_prev * s_wfc   # float logit = fc_scale * integer score
    return params


# --------------------------------------------------------------------------- integer model

def quantize_input(x, s_in):
    """Quantize ToTensor images (float32 in [0, 1]) to signed 8-bit like the Brevitas input layer."""
    return torch.clamp(torch.round(x / torch.tensor(s_in, dtype=torch.float32)), -128, 127).to(torch.int64)


def conv_int(x, w):
    """Exact integer 3x3 valid convolution (float64 is exact for these magnitudes)."""
    return F.conv2d(x.double(), torch.from_numpy(w).double()).round().to(torch.int64)


def apply_thresholds(acc, thr):
    """4-bit activation = number of per-channel thresholds that acc meets or exceeds."""
    t = torch.from_numpy(thr)                       # (OC, 15), ascending per channel
    q = torch.zeros_like(acc)
    for k in range(N_THR):
        q += (acc >= t[:, k].view(1, -1, 1, 1)).to(torch.int64)
    return q


def int_forward(x_int, params):
    """Run the integer-only network. Returns a dict with every hardware-visible tensor."""
    out = {"in": x_int}
    convs = params["conv"]
    h = x_int
    for i, layer in enumerate(convs):
        acc = conv_int(h, layer["w"])
        assert acc.abs().max().item() <= ACC_MAX, f"conv{i + 1} accumulator overflows {ACC_W} bits"
        h = apply_thresholds(acc, layer["thr"])
        if i in (1, 3):
            h = F.max_pool2d(h.double(), 2).to(torch.int64)
        out[f"l{i + 1}"] = h                        # l1: conv1, l2: pool1, l3: conv3, l4: pool2
    flat = h.flatten(1)                             # (N, 512) in (c, y, x) order like nn.Flatten
    scores = flat.double() @ torch.from_numpy(params["fc_w"]).double().T
    out["scores"] = scores.round().to(torch.int64)
    assert out["scores"].abs().max().item() <= ACC_MAX, f"fc accumulator overflows {ACC_W} bits"
    out["pred"] = out["scores"].argmax(dim=1)
    return out


# --------------------------------------------------------------------------- verification

def verify(model, params, images, labels, batch=1000):
    """Compare the integer model with Brevitas on the given images; return int predictions."""
    net = model.net
    # (index in QuantMNIST.net, scale) of each layer output the hardware stores:
    # conv1 ReLU, pool1, conv3 ReLU, pool2
    taps = {"l1": (3, params["conv"][0]["s_out"]), "l2": (7, params["conv"][1]["s_out"]),
            "l3": (10, params["conv"][2]["s_out"]), "l4": (14, params["conv"][3]["s_out"])}
    captured = {}
    hooks = [net[idx].register_forward_hook(lambda m, i, o, n=name: captured.__setitem__(n, o))
             for name, (idx, _) in taps.items()]

    mismatches = {name: 0 for name in taps}
    totals = {name: 0 for name in taps}
    in_mismatch = 0
    float_preds, int_preds = [], []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            x = images[start:start + batch]
            logits = model(x)
            float_preds.append(logits.argmax(dim=1))

            x_int = quantize_input(x, params["s_in"])
            ref_in = torch.round(net[0](x) / params["s_in"]).to(torch.int64)
            in_mismatch += (ref_in != x_int).sum().item()

            res = int_forward(x_int, params)
            int_preds.append(res["pred"])
            for name, (_, s) in taps.items():
                ref = torch.round(captured[name] / s).to(torch.int64)
                mismatches[name] += (ref != res[name]).sum().item()
                totals[name] += ref.numel()
    for h in hooks:
        h.remove()

    float_preds = torch.cat(float_preds)
    int_preds = torch.cat(int_preds)
    print(f"Input quantization mismatches: {in_mismatch}")
    for name in taps:
        print(f"  {name}: {mismatches[name]} / {totals[name]} activations differ from Brevitas")
    print(f"Brevitas accuracy:      {(float_preds == labels).float().mean():.4%}")
    print(f"Integer-model accuracy: {(int_preds == labels).float().mean():.4%}")
    print(f"Prediction agreement:   {(float_preds == int_preds).float().mean():.4%}")
    return int_preds


# --------------------------------------------------------------------------- file writers

def pack(values, bits):
    """Pack integers into one word, element 0 in the least significant bits (two's complement)."""
    word, mask = 0, (1 << bits) - 1
    for i, v in enumerate(values):
        word |= (int(v) & mask) << (i * bits)
    return word


def write_mem(path, words, width):
    """Write one hex word per line for $readmemh."""
    digits = (width + 3) // 4
    path.write_text("".join(f"{w:0{digits}x}\n" for w in words))


def write_conv_roms(out_dir, name, w, thr, pe):
    """Weight and threshold ROMs in the layout conv_layer.sv expects."""
    oc, ic = w.shape[:2]
    assert oc % pe == 0, f"{name}: PE={pe} must divide OC={oc}"
    folds = oc // pe
    w_words = []
    for f in range(folds):
        for ky in range(3):
            for kx in range(3):
                lanes = [w[f * pe + p, i, ky, kx] for p in range(pe) for i in range(ic)]
                w_words.append(pack(lanes, 4))
    write_mem(out_dir / f"{name}_w.mem", w_words, pe * ic * 4)

    t_words = [int(t) & ((1 << ACC_W) - 1) for t in thr.flatten()]   # entry oc*15 + k
    write_mem(out_dir / f"{name}_t.mem", t_words, ACC_W)


def write_fc_rom(out_dir, w_fc, npix=16, channels=32):
    """Word j*npix + p holds W[j, c*npix + p] for c = 0..channels-1."""
    words = [pack([w_fc[j, c * npix + p] for c in range(channels)], 4)
             for j in range(w_fc.shape[0]) for p in range(npix)]
    write_mem(out_dir / "fc_w.mem", words, channels * 4)


def fmap_words(fmap):
    """(C, H, W) activations -> one packed word per pixel in raster order."""
    c, h, w = fmap.shape
    return [pack(fmap[:, y, x].tolist(), 4) for y in range(h) for x in range(w)]


def write_test_vectors(tv_dir, res, n):
    """Input, per-layer outputs and scores + prediction of the first n images, for the testbenches."""
    tv_dir.mkdir(parents=True, exist_ok=True)
    for old in tv_dir.glob("img*_*.mem"):
        old.unlink()
    for i in range(n):
        write_mem(tv_dir / f"img{i}_in.mem", [int(v) & 0xFF for v in res["in"][i, 0].flatten()], 8)
        write_mem(tv_dir / f"img{i}_l1.mem", fmap_words(res["l1"][i]), 64)
        write_mem(tv_dir / f"img{i}_l2.mem", fmap_words(res["l2"][i]), 64)
        write_mem(tv_dir / f"img{i}_l3.mem", fmap_words(res["l3"][i]), 128)
        write_mem(tv_dir / f"img{i}_l4.mem", fmap_words(res["l4"][i]), 128)
        out = [int(s) & 0xFFFFFFFF for s in res["scores"][i]] + [int(res["pred"][i])]
        write_mem(tv_dir / f"img{i}_out.mem", out, 32)


def write_cfg_pkg(path, pe, num_tv):
    """SystemVerilog package with the PE per conv layer and the number of test vectors."""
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
    """Input-quantization lookup table and a test subset for the board driver."""
    pynq_dir.mkdir(parents=True, exist_ok=True)
    pixel = torch.arange(256, dtype=torch.float32).div(255).view(1, 1, 16, 16)  # same as ToTensor
    lut = quantize_input(pixel, params["s_in"]).flatten().tolist()
    (pynq_dir / "model_params.json").write_text(json.dumps({
        "input_scale": params["s_in"],
        "input_lut": lut,                 # uint8 pixel value -> int8 network input
        "logit_scale": params["fc_scale"],
    }, indent=1))
    np.savez_compressed(pynq_dir / "test_images.npz", images=images_u8, labels=labels,
                        expected_pred=preds)


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="model_state.pt")
    parser.add_argument("--pe", default="16,16,8,8", help="output channels in parallel for conv1..conv4")
    parser.add_argument("--num-tv", type=int, default=10, help="test-vector images for the testbenches")
    parser.add_argument("--num-board", type=int, default=1000, help="test images saved for the PYNQ driver")
    args = parser.parse_args()
    pe = [int(p) for p in args.pe.split(",")]
    assert len(pe) == 4

    model = load_model(QuantMNIST(), args.model, torch.device("cpu"))
    model.eval()
    params = extract_params(model)
    print(f"Input scale {params['s_in']:.6g}; activation scales "
          + ", ".join(f"{c['s_out']:.4g}" for c in params["conv"]))

    test = datasets.MNIST(root="data", train=False, download=True, transform=ToTensor())
    images = test.data.unsqueeze(1).float().div(255)        # identical to ToTensor()
    labels = test.targets
    int_preds = verify(model, params, images, labels)

    mem_dir = HW / "mem"
    mem_dir.mkdir(parents=True, exist_ok=True)
    for i, layer in enumerate(params["conv"]):
        write_conv_roms(mem_dir, f"conv{i + 1}", layer["w"], layer["thr"], pe[i])
    write_fc_rom(mem_dir, params["fc_w"])

    with torch.no_grad():
        res = int_forward(quantize_input(images[:args.num_tv], params["s_in"]), params)
    write_test_vectors(mem_dir / "tv", res, args.num_tv)
    write_cfg_pkg(HW / "rtl" / "cnn_cfg_pkg.sv", pe, args.num_tv)
    write_pynq_assets(HW / "pynq", params, test.data[:args.num_board].numpy(),
                      labels[:args.num_board].numpy(), int_preds[:args.num_board].numpy())
    print(f"Wrote ROMs and {args.num_tv} test vectors to {mem_dir}, PE = {pe}")


if __name__ == "__main__":
    main()
