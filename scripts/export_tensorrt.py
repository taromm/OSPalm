"""Export an OpenSpecPalm checkpoint to an NVIDIA TensorRT FP16 engine.

Pipeline
--------
    PyTorch ckpt (best.pt)
        |
        | wrap as FeatureExtractor (backbone + bn_neck -> bn_feat)
        v
    ONNX (opset 17)
        |
        | TensorRT 10.x OnnxParser + Builder, FP16 enabled
        v
    Serialized engine (*.plan)

The exported engine reproduces exactly the inference path used at evaluation
time (cosine matching on `bn_feat`), and therefore the latency it reports is
directly comparable to the PyTorch ``forward + bn_neck`` cost.

Usage
-----
    # Export from a trained checkpoint
    python scripts/export_tensorrt.py \
        --ckpt train_log/casia_fflnet_open_fold0_dinov2b_*/best.pt \
        --out_dir trt_export

    # Architecture-only export (random init; sufficient for latency benchmarks)
    python scripts/export_tensorrt.py --no_ckpt --out_dir trt_export

    # Also benchmark the resulting engine
    python scripts/export_tensorrt.py --ckpt path/to/best.pt --benchmark
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import CrossSpectralDINOv2, LoRAConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
def setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("export_trt")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s | %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(out_dir / "export_tensorrt.log", mode="w")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class FeatureExtractor(torch.nn.Module):
    """Wraps a trained CrossSpectralDINOv2 to expose only the path that is
    actually used at inference time: backbone -> bn_neck -> bn_feat.
    """

    def __init__(self, model: CrossSpectralDINOv2) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.bn_neck = model.bn_neck

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn_neck(self.backbone(x))


def build_model_random(img_size: int, num_classes: int) -> Tuple[FeatureExtractor, int]:
    lora_cfg = LoRAConfig(enable=True, rank=8, alpha=16, dropout=0.0)
    model = CrossSpectralDINOv2(
        backbone="vit_base_patch14_dinov2.lvd142m",
        pretrained=False,
        num_classes=num_classes,
        img_size=img_size,
        proj_dim=128,
        freeze_backbone=True,
        lora=lora_cfg,
        apa_s=30.0,
        apa_m=0.5,
    )
    model.eval()
    return FeatureExtractor(model).eval(), img_size


def build_model_from_ckpt(ckpt_path: Path, logger: logging.Logger
                          ) -> Tuple[FeatureExtractor, int]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    mcfg = cfg["model"]
    img_size = int(cfg["data"]["img_size"])
    lora_cfg = LoRAConfig(
        enable=mcfg["lora"]["enable"],
        rank=mcfg["lora"]["rank"],
        alpha=mcfg["lora"]["alpha"],
        dropout=mcfg["lora"].get("dropout", 0.0),
    )
    head_w = state["model"].get("classifier.weight")
    num_classes = int(head_w.shape[0]) if head_w is not None else int(cfg.get("model", {}).get("num_classes", 200))
    model = CrossSpectralDINOv2(
        backbone=mcfg["backbone"],
        pretrained=False,
        num_classes=num_classes,
        img_size=img_size,
        proj_dim=mcfg.get("proj_dim", 128),
        freeze_backbone=mcfg.get("freeze_backbone", True),
        lora=lora_cfg,
        apa_s=cfg["loss"]["apa_s"],
        apa_m=cfg["loss"]["apa_m"],
    )
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    logger.info(f"[load] ckpt={ckpt_path} img_size={img_size} "
                f"num_classes={num_classes} | missing={len(missing)} "
                f"unexpected={len(unexpected)}")
    if missing:
        logger.info(f"  missing example: {missing[:3]}")
    if unexpected:
        logger.info(f"  unexpected example: {unexpected[:3]}")
    model.eval()
    return FeatureExtractor(model).eval(), img_size


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------
def export_onnx(model: FeatureExtractor, onnx_path: Path, img_size: int,
                opset: int, logger: logging.Logger) -> None:
    logger.info(f"[onnx] exporting feature extractor to {onnx_path} (opset={opset})")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu().eval().float()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["bn_feat"],
        opset_version=opset,
        dynamic_axes=None,  # static batch=1, static H/W => best engine plan
    )
    try:
        import onnx  # type: ignore
        m = onnx.load(str(onnx_path))
        onnx.checker.check_model(m)
        logger.info(f"[onnx] check_model OK, ir={m.ir_version}, "
                    f"opset={m.opset_import[0].version}")
    except Exception as e:  # pragma: no cover
        logger.warning(f"[onnx] check_model skipped: {e}")


# ---------------------------------------------------------------------------
# TensorRT engine build
# ---------------------------------------------------------------------------
def build_tensorrt_engine(onnx_path: Path, plan_path: Path,
                          workspace_gb: int, fp16: bool,
                          logger: logging.Logger) -> None:
    import tensorrt as trt  # type: ignore

    logger.info(f"[trt] building {'FP16' if fp16 else 'FP32'} engine: "
                f"{onnx_path} -> {plan_path}")
    plan_path.parent.mkdir(parents=True, exist_ok=True)

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)

    # parse_from_file lets the parser resolve external-data weight blobs
    # (recent torch.onnx exporters write the tensor blob as a sibling .data file).
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            logger.error(f"[trt][parser] {parser.get_error(i)}")
        raise RuntimeError("ONNX parsing failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                                 workspace_gb * (1 << 30))
    if fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("[trt] enabled FP16")
        else:
            logger.warning("[trt] platform_has_fast_fp16=False, falling back to FP32")

    input_tensor = network.get_input(0)
    logger.info(f"[trt] input='{input_tensor.name}' shape={input_tensor.shape}")

    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Failed to build serialized network")
    plan_bytes = bytes(serialized)
    logger.info(f"[trt] build done in {time.time()-t0:.1f}s, "
                f"plan_size={len(plan_bytes)/1024/1024:.1f} MB")

    with open(plan_path, "wb") as f:
        f.write(plan_bytes)


# ---------------------------------------------------------------------------
# Optional benchmark
# ---------------------------------------------------------------------------
def benchmark_engine(plan_path: Path, device_index: int, img_size: int,
                     warmup: int, iters: int,
                     logger: logging.Logger) -> Dict[str, float]:
    import tensorrt as trt  # type: ignore

    logger.info(f"[bench] batch=1, input=1x3x{img_size}x{img_size}, "
                f"warmup={warmup}, iters={iters}")
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    with open(plan_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize {plan_path}")

    context = engine.create_execution_context()
    in_name = engine.get_tensor_name(0)
    out_name = engine.get_tensor_name(1)

    device = torch.device(f"cuda:{device_index}")
    x = torch.randn(1, 3, img_size, img_size, device=device, dtype=torch.float32)
    out_shape = tuple(engine.get_tensor_shape(out_name))
    y = torch.empty(out_shape, device=device, dtype=torch.float32)

    context.set_tensor_address(in_name, x.data_ptr())
    context.set_tensor_address(out_name, y.data_ptr())

    stream = torch.cuda.Stream(device=device)
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    times: List[float] = []
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            context.execute_async_v3(stream_handle=stream.cuda_stream)
        stream.synchronize()
        for _ in range(iters):
            starter.record(stream)
            context.execute_async_v3(stream_handle=stream.cuda_stream)
            ender.record(stream)
            stream.synchronize()
            times.append(starter.elapsed_time(ender))

    arr = np.asarray(times, dtype=np.float64)
    summary = {
        "n": int(arr.size),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }
    logger.info(f"[bench] mean={summary['mean_ms']:.2f} ms  "
                f"std={summary['std_ms']:.2f}  median={summary['median_ms']:.2f}  "
                f"p90={summary['p90_ms']:.2f}")
    return summary


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=None,
                   help="Path to a trained OpenSpecPalm checkpoint (best.pt). "
                        "If omitted, falls back to a random-initialized model "
                        "with the same architecture -- useful for latency-only runs.")
    p.add_argument("--no_ckpt", action="store_true",
                   help="Explicitly opt into architecture-only export.")
    p.add_argument("--out_dir", type=Path,
                   default=Path("trt_export"),
                   help="Directory to write the .onnx and .plan files (relative paths "
                        "resolve against the current working directory).")
    p.add_argument("--onnx_name", type=str, default="openspecpalm_feat.onnx")
    p.add_argument("--plan_name", type=str, default="openspecpalm_feat_fp16.plan")
    p.add_argument("--img_size", type=int, default=518,
                   help="Static input resolution (overridden by ckpt cfg if --ckpt is given).")
    p.add_argument("--num_classes", type=int, default=200,
                   help="Used only when no --ckpt is provided.")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--workspace_gb", type=int, default=8)
    p.add_argument("--fp32", action="store_true", help="Disable FP16 (build FP32 engine).")
    p.add_argument("--skip_onnx", action="store_true",
                   help="Reuse existing ONNX at out_dir/onnx_name.")
    p.add_argument("--skip_engine", action="store_true",
                   help="Reuse existing engine at out_dir/plan_name.")
    p.add_argument("--benchmark", action="store_true",
                   help="Time the built engine after construction.")
    p.add_argument("--device", type=int, default=0,
                   help="CUDA device index for benchmarking.")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    logger = setup_logger(out_dir)
    logger.info("=" * 72)
    logger.info("OpenSpecPalm -> TensorRT FP16 engine exporter")
    logger.info("=" * 72)

    onnx_path = out_dir / args.onnx_name
    plan_path = out_dir / args.plan_name

    # ---- Build model ----
    if not args.skip_onnx:
        if args.ckpt is not None and not args.no_ckpt:
            if not args.ckpt.exists():
                raise FileNotFoundError(args.ckpt)
            model, img_size = build_model_from_ckpt(args.ckpt, logger)
        else:
            logger.info(f"[model] random init (no checkpoint); "
                        f"img_size={args.img_size} num_classes={args.num_classes}")
            model, img_size = build_model_random(args.img_size, args.num_classes)
        export_onnx(model, onnx_path, img_size, args.opset, logger)
    else:
        img_size = args.img_size
        logger.info(f"[onnx] skipped, reusing {onnx_path}")

    # ---- Build TensorRT engine ----
    if not args.skip_engine:
        build_tensorrt_engine(onnx_path, plan_path, args.workspace_gb,
                              fp16=not args.fp32, logger=logger)
    else:
        logger.info(f"[trt] skipped, reusing {plan_path}")

    # ---- Optional benchmark ----
    if args.benchmark:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available; cannot benchmark.")
        torch.cuda.set_device(args.device)
        summary = benchmark_engine(plan_path, args.device, img_size,
                                   args.warmup, args.iters, logger)
        bench_path = out_dir / "latency_tensorrt.json"
        bench_path.write_text(json.dumps({"summary": summary,
                                          "config": {
                                              "img_size": img_size,
                                              "warmup": args.warmup,
                                              "iters": args.iters,
                                              "fp16": not args.fp32,
                                          }}, indent=2))
        logger.info(f"[bench] summary written to {bench_path}")

    logger.info("done.")


if __name__ == "__main__":
    main()
