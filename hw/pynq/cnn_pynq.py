"""Run the CNN accelerator overlay on a PYNQ-Z2.

    sudo python3 cnn_pynq.py                        # hardware check on test_images.npz
    sudo python3 cnn_pynq.py test_data              # classify and time every picture in a folder
    sudo python3 cnn_pynq.py test_data/0000_7.png   # or single pictures

time_pictures() and plot_pictures() are also used by cnn-trainer/src/benchmark.py on the PC.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PICTURE_TYPES = {".png", ".bmp", ".gif", ".jpg", ".jpeg"}
NPIX = 784  # int8 pixels in
NOUT = 13   # int32 words out: scores[0..9], digit, run cycles, stream cycles

# AXI DMA registers (simple mode), as 32-bit word indexes
MM2S_DMACR, MM2S_DMASR, MM2S_SA, MM2S_LENGTH = 0x00 // 4, 0x04 // 4, 0x18 // 4, 0x28 // 4
S2MM_DMACR, S2MM_DMASR, S2MM_DA, S2MM_LENGTH = 0x30 // 4, 0x34 // 4, 0x48 // 4, 0x58 // 4
DMACR_RUN, DMACR_RESET = 0x1, 0x4
DMASR_IDLE, DMASR_ERRORS = 0x2, 0x70
POLL_LIMIT = 1_000_000  # about 2 s


class CnnAccel:
    """predict() drives the DMA registers directly; predict_pynq() uses PYNQ's
    DMA driver (about 7x slower) for comparison."""

    def __init__(self, bitfile=HERE / "cnn_accel.bit", params=HERE / "model_params.json"):
        from pynq import Overlay, allocate
        self.overlay = Overlay(str(bitfile))
        self.dma = self.overlay.dma
        try:
            from pynq import Clocks
            self.clock_mhz = float(Clocks.fclk0_mhz)
        except Exception:
            self.clock_mhz = 100.0
        p = json.loads(Path(params).read_text())
        self.lut = np.array(p["input_lut"], dtype=np.int8)  # uint8 pixel -> int8 input
        self.table = self.lut.view(np.uint8).tobytes()
        self.logit_scale = p["logit_scale"]

        # Uncached buffers avoid a ~145 us cache flush/invalidate per transfer;
        # memoryviews are much faster than numpy for element access.
        self._allocate = allocate
        self.in_buf = allocate(shape=(NPIX,), dtype=np.int8, cacheable=False)
        self.out_buf = allocate(shape=(NOUT,), dtype=np.int32, cacheable=False)
        self._in_addr, self._out_addr = self.in_buf.physical_address, self.out_buf.physical_address
        self._in = memoryview(self.in_buf).cast("B")
        self._out = memoryview(self.out_buf).cast("B").cast("i")
        self._regs = memoryview(self.dma.mmio.array).cast("B").cast("I")
        self._pynq_bufs = None
        self.run_cycles = self.stream_cycles = 0
        self.reset()

    def reset(self):
        regs = self._regs
        regs[MM2S_DMACR] = DMACR_RESET  # resets both channels
        for _ in range(POLL_LIMIT):
            if not regs[MM2S_DMACR] & DMACR_RESET:
                break
        regs[MM2S_DMACR] = DMACR_RUN
        regs[S2MM_DMACR] = DMACR_RUN
        self._direct = True

    def predict(self, image_u8):
        """Classify a 28x28 uint8 image; returns (digit, integer scores)."""
        if not self._direct:
            self.reset()
        self._in[:] = np.asarray(image_u8, dtype=np.uint8).tobytes().translate(self.table)
        regs = self._regs
        regs[S2MM_DA] = self._out_addr
        regs[S2MM_LENGTH] = NOUT * 4  # arm receive before sending
        regs[MM2S_SA] = self._in_addr
        regs[MM2S_LENGTH] = NPIX
        for _ in range(POLL_LIMIT):
            status = regs[S2MM_DMASR]
            if status & (DMASR_IDLE | DMASR_ERRORS):
                break
        else:
            self.reset()
            raise TimeoutError("the accelerator did not answer")
        if status & DMASR_ERRORS or regs[MM2S_DMASR] & DMASR_ERRORS:
            self.reset()
            raise RuntimeError(f"DMA error, status {status:#x}")
        out = self._out.tolist()
        self.run_cycles, self.stream_cycles = out[11], out[12]
        return out[10], out[:10]

    def predict_pynq(self, image_u8):
        if self._pynq_bufs is None:
            self._pynq_bufs = (self._allocate(shape=(NPIX,), dtype=np.int8),
                               self._allocate(shape=(NOUT,), dtype=np.int32))
        in_buf, out_buf = self._pynq_bufs
        self._direct = False
        in_buf[:] = self.lut[np.asarray(image_u8, dtype=np.uint8).reshape(NPIX)]
        in_buf.flush()
        self.dma.recvchannel.transfer(out_buf)
        self.dma.sendchannel.transfer(in_buf)
        self.dma.sendchannel.wait()
        self.dma.recvchannel.wait()
        out_buf.invalidate()
        self.run_cycles, self.stream_cycles = int(out_buf[11]), int(out_buf[12])
        return int(out_buf[10]), out_buf[:10].tolist()

    @property
    def run_us(self):
        """Network time for the last image."""
        return self.run_cycles / self.clock_mhz

    @property
    def stream_us(self):
        """Network time plus streaming the pixels in."""
        return self.stream_cycles / self.clock_mhz

    def probabilities(self, scores):
        z = np.asarray(scores, dtype=np.float64) * self.logit_scale
        e = np.exp(z - z.max())
        return e / e.sum()


def find_pictures(args):
    paths = []
    for arg in map(Path, args):
        if arg.is_dir():
            paths += sorted(p for p in arg.iterdir() if p.suffix.lower() in PICTURE_TYPES)
        else:
            paths.append(arg)
    return paths


def load_picture(source):
    from PIL import Image
    with Image.open(source) as img:
        a = np.array(img.convert("L"))
    if a.shape != (28, 28):
        raise ValueError(f"expected a 28x28 MNIST picture, got {a.shape[1]}x{a.shape[0]}")
    return a


def label_of(path):
    """True digit from a name like 0042_7.png, else None."""
    tail = Path(path).stem.rsplit("_", 1)[-1]
    return int(tail) if len(tail) == 1 and tail.isdigit() else None


def time_pictures(paths, predict, platform, warmup=10, accel_us=None):
    """Classify each picture with predict(image_u8) -> digit, timing load and infer.

    accel_us(), if given, is called after each predict() for the accelerator's own time.
    Prints a table and summary; returns one dict per picture.
    """
    paths = list(paths)
    if not paths:
        raise ValueError("no pictures to time")
    first = load_picture(paths[0])
    for _ in range(warmup):
        predict(first)

    keys = ["load_us", "infer_us", "total_us"] + (["accel_us"] if accel_us else [])
    print(f"{'picture':<16}{'label':>6}{'pred':>6}" + "".join(f"{k.replace('_', ' '):>10}" for k in keys))
    rows = []
    for path in paths:
        t0 = time.perf_counter()
        try:
            img = load_picture(path)
        except (OSError, ValueError) as e:
            print(f"{Path(path).name:<16}skipped: {e}")
            continue
        t1 = time.perf_counter()
        digit = predict(img)
        t2 = time.perf_counter()
        row = {"name": Path(path).name, "label": label_of(path), "pred": digit, "image": img,
               "load_us": (t1 - t0) * 1e6, "infer_us": (t2 - t1) * 1e6, "total_us": (t2 - t0) * 1e6}
        if accel_us:
            row["accel_us"] = accel_us()
        rows.append(row)
        label = "?" if row["label"] is None else row["label"]
        mark = "" if row["label"] in (None, digit) else "  <- wrong"
        print(f"{row['name']:<16}{label:>6}{digit:>6}" + "".join(f"{row[k]:>10.0f}" for k in keys) + mark)

    print(f"\n{platform}: {len(rows)} pictures ({warmup} warm-up runs not counted)")
    print(f"{'':<10}{'mean':>10}{'median':>10}{'min':>10}{'max':>10}")
    for key in keys:
        v = np.array([r[key] for r in rows])
        print(f"{key:<10}{v.mean():>10.0f}{np.median(v):>10.0f}{v.min():>10.0f}{v.max():>10.0f}")
    print(f"throughput {1e6 / np.mean([r['total_us'] for r in rows]):.0f} pictures/s (one at a time)")
    labelled = [r for r in rows if r["label"] is not None]
    if labelled:
        right = sum(r["pred"] == r["label"] for r in labelled)
        print(f"accuracy   {right / len(labelled):.2%} ({right}/{len(labelled)})")
    return rows


def plot_pictures(rows, title=None, n=24):
    """Grid of the first n pictures with prediction and infer time (red = wrong)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 8, figsize=(13, 5.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, rows[:n]):
        ax.imshow(r["image"], cmap="gray")
        ok = r["label"] is None or r["pred"] == r["label"]
        ax.set_title(f"{r['pred']}  ({r['infer_us']:.0f} us)", color="green" if ok else "red", fontsize=10)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def run_test_set(accel):
    """Check the board matches the PC integer model on test_images.npz, with both drivers."""
    data = np.load(HERE / "test_images.npz")
    images, labels, expected = data["images"], data["labels"], data["expected_pred"]
    n = len(images)
    times = {}
    for name, predict in (("PYNQ DMA driver", accel.predict_pynq), ("direct registers", accel.predict)):
        preds = np.empty(n, dtype=np.int64)
        run = np.empty(n)
        start = time.perf_counter()
        for i, img in enumerate(images):
            preds[i], _ = predict(img)
            run[i] = accel.run_cycles
        times[name] = (time.perf_counter() - start) / n * 1e6
        print(f"{name}: {n} images, accuracy {(preds == labels).mean():.2%}, "
              f"matches the PC integer model {(preds == expected).mean():.2%}")

    print(f"\nper image ({accel.clock_mhz:.0f} MHz clock)")
    print(f"  accelerator, network only     {run.mean():8.0f} cycles = {accel.run_us:6.1f} us")
    print(f"  accelerator, pixels streamed  {accel.stream_cycles:8.0f} cycles = {accel.stream_us:6.1f} us")
    for name, us in times.items():
        print(f"  predict() via {name:<17}{us:>15.1f} us")


if __name__ == "__main__":
    accel = CnnAccel()
    if len(sys.argv) > 1:
        time_pictures(find_pictures(sys.argv[1:]), lambda img: accel.predict(img)[0],
                      f"FPGA (PYNQ-Z2, {accel.clock_mhz:.0f} MHz)", accel_us=lambda: accel.run_us)
    else:
        run_test_set(accel)
