"""Apply the published rank-two edit to an original Qwen4-35B-A3B MLX or GGUF checkpoint."""
import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np

if TYPE_CHECKING:
    from gguf import ReaderTensor

EDIT_SHA256 = "e21d8173df3f732ae308ce8fbcee6bdf97f51701817b956d5c45ad21a009ce91"
PARTS = ("weight", "scales", "biases")
GGUF_PROJECTIONS = {
    "mlp.experts.down_proj": ("ffn_down_exps", (512, 2048, 256)),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp", (512, 2048)),
    "linear_attn.out_proj.weight": ("ssm_out", (4096, 2048)),
    "self_attn.o_proj.weight": ("attn_output", (4096, 2048)),
}
GGUF_EDIT_TYPES = frozenset("""
    F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K
    IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS
""".split())


class Tensor:
    def __init__(self, path, header_size, metadata):
        self.path = path
        start, end = metadata["data_offsets"]
        self.offset = header_size + start
        self.shape = tuple(metadata["shape"])
        self.dtype = metadata["dtype"]
        self.experts = self.shape[0] if len(self.shape) == 3 else 1
        self.stride = (end - start) // self.experts
        size = {"BF16": 2, "U32": 4}[self.dtype]
        if end - start != int(np.prod(self.shape)) * size or header_size + end > path.stat().st_size:
            raise ValueError(f"Invalid tensor range in {path}")

    def read(self, expert):
        with self.path.open("rb") as f:
            data = os.pread(f.fileno(), self.stride, self.offset + expert * self.stride)
        dtype = "<u2" if self.dtype == "BF16" else "<u4"
        array = mx.array(np.frombuffer(data, dtype=dtype).reshape(self.shape[-2:]))
        return array.view(mx.bfloat16) if self.dtype == "BF16" else array

    def write(self, directory, expert, data):
        if len(data) != self.stride:
            raise ValueError("Requantized tensor changed size")
        with (directory / self.path.name).open("r+b") as f:
            offset = self.offset + expert * self.stride
            if os.pwrite(f.fileno(), data, offset) != len(data):
                raise OSError("Incomplete tensor write")


def load_edits(edit):
    if hashlib.sha256(edit.read_bytes()).hexdigest() != EDIT_SHA256:
        raise ValueError("Unexpected edit.safetensors SHA-256")
    edits = mx.load(str(edit))
    names = sorted(key[:-2] for key in edits if key.endswith(".B"))
    if len(names) != 78 or set(edits) != {name + suffix for name in names for suffix in (".B", ".s")}:
        raise ValueError("Expected one basis and strength for each of 78 modules")
    return [(name, edits[name + ".B"], edits[name + ".s"].item()) for name in names]


def targets(source, edit):
    edits = load_edits(edit)
    config = json.loads((source / "config.json").read_bytes())["quantization"]
    index = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]
    headers = {}
    for shard in set(index.values()):
        if Path(shard).name != shard:
            raise ValueError(f"Expected a flat Hybrid shard name: {shard}")
        with (source / shard).open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            headers[shard] = (8 + size, json.loads(f.read(size)))

    result = []
    for name, basis, strength in edits:
        key = (name.removesuffix(".weight").replace("model.language_model.", "language_model.model.")
               .replace(".experts.", ".switch_mlp."))
        options = config[key]
        tensors = []
        for suffix in PARTS:
            part = f"{key}.{suffix}"
            shard = index[part]
            size, metadata = headers[shard]
            tensors.append(Tensor(source / shard, size, metadata[part]))
        weight, scales, biases = tensors
        if not (basis.shape == (2048, 2) and strength == 1.5
                and options["mode"] == "affine" and options["group_size"] == 64
                and options["bits"] in (5, 8) and len(weight.shape) in (2, 3)
                and weight.dtype == "U32" and scales.dtype == biases.dtype == "BF16"
                and scales.shape == biases.shape and weight.shape[:-1] == scales.shape[:-1]
                and weight.shape[-2] == basis.shape[0]
                and weight.shape[-1] * 32 == scales.shape[-1] * options["group_size"] * options["bits"]):
            raise ValueError(f"Incompatible Hybrid tensor layout: {key}")
        result.append((key, basis, strength, options, tensors))
    return result


def apply_edit(original, basis, strength):
    return original - strength * (basis @ (basis.T @ original))


def edit_matrix(target, expert):
    _, basis, strength, options, parts = target
    packed, scales, biases = (part.read(expert) for part in parts)
    original = mx.dequantize(packed, scales, biases, dtype=mx.float32, **options)
    edited = apply_edit(original, basis, strength)
    weight, scales, biases = mx.quantize(edited, **options)
    arrays = (weight, scales.astype(mx.bfloat16).view(mx.uint16), biases.astype(mx.bfloat16).view(mx.uint16))
    return tuple(np.asarray(array).tobytes() for array in arrays)


def write_local_edits(stage, plan):
    for target in plan:
        name, parts = target[0], target[-1]
        print(f"Editing {name}", flush=True)
        for expert in range(parts[0].experts):
            for part, data in zip(parts, edit_matrix(target, expert)):
                part.write(stage, expert, data)


def copy_checkpoint_file(libc, source, output, same_volume):
    if not same_volume:
        shutil.copyfile(source, output)
    elif libc.clonefile(os.fsencode(source), os.fsencode(output), 0):
        raise OSError(ctypes.get_errno(), "APFS clonefile failed", str(source))


def publish_checkpoint(libc, stage, output):
    # Darwin RENAME_EXCL also protects against another writer finishing first.
    if libc.renamex_np(os.fsencode(stage), os.fsencode(output), 4):
        raise OSError(ctypes.get_errno(), "Could not publish new copy", str(output))


def convert(source, edit, output, write_tensors=write_local_edits):
    mx.set_default_device(mx.cpu)
    plan = targets(source, edit)
    if output is None:
        # Exercise the numeric path for one matrix of each distinct projector type.
        checked = set()
        for target in plan:
            kind = tuple(target[0].split(".")[-2:])
            if kind not in checked:
                blocks = edit_matrix(target, 0)
                if any(len(data) != part.stride for data, part in zip(blocks, target[-1])):
                    raise ValueError(f"Unexpected repacked size: {target[0]}")
                checked.add(kind)
        print(f"Verified {len(plan)} target layouts and requantized {len(checked)} sample matrices")
        return

    if os.path.lexists(output) or output.resolve().is_relative_to(source):
        raise ValueError("Choose a new output directory outside the input directory")
    files = [p for p in source.iterdir() if not p.name.startswith(".")]
    if any(not p.is_file() or p.is_symlink() for p in files):
        raise ValueError("Use the flat, merged Hybrid weights directory as input")
    same_volume = source.stat().st_dev == output.parent.stat().st_dev
    changed = sum(part.stride * part.experts for target in plan for part in target[-1])
    required = changed if same_volume else sum(p.stat().st_size for p in files)
    if shutil.disk_usage(output.parent).free < required + 128 * 1024**2:
        raise OSError(f"Insufficient free space for {required:,} bytes of model data")

    # Only edit verified original shards. An edited copy has the same tensor layout.
    hashes = json.loads((Path(__file__).resolve().parent / "sources/merged-sha256.json").read_text())
    for path in sorted({part.path for target in plan for part in target[-1]}):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hashes[path.name]:
                raise ValueError(f"Expected the original Hybrid shard: {path.name}")

    libc = ctypes.CDLL(None, use_errno=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".hybrid-edit-") as tmp:
        stage = Path(tmp) / "weights"
        stage.mkdir()
        for path in files:
            copy_checkpoint_file(libc, path, stage / path.name, same_volume)
        write_tensors(stage, plan)
        publish_checkpoint(libc, stage, output)
    print(f"Saved {output}")


def open_gguf(path):
    try:
        from gguf import GGUFReader
    except ModuleNotFoundError as exc:
        if exc.name != "gguf":
            raise
        raise ValueError("Install llama.cpp's gguf-py package for GGUF editing") from exc
    if not path.is_file():
        raise ValueError(f"Missing GGUF file: {path}")
    reader = GGUFReader(path)
    if reader.byte_order != "I":
        raise ValueError(f"Expected little-endian GGUF: {path}")
    return reader


def gguf_field(reader, name, default=None):
    field = reader.fields.get(name)
    return default if field is None else field.contents()


def gguf_checkpoint(source):
    first = open_gguf(source)
    count = gguf_field(first, "split.count", 1)
    if gguf_field(first, "split.no", 0) != 0:
        raise ValueError("Use the first GGUF shard as --model")
    if gguf_field(first, "general.architecture") != "qwen4exp":
        raise ValueError("Expected a Qwen4-35B-A3B GGUF (qwen4exp)")
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"Invalid GGUF split.count in {source}")
    if count > 1:
        split = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", source.name, re.IGNORECASE)
        if split is None or int(split[2]) != count:
            raise ValueError("Expected the original GGUF split filenames")
        paths = [source.with_name(f"{split[1]}-{i:05d}-of-{count:05d}{source.suffix}")
                 for i in range(1, count + 1)]
    else:
        paths = [source]

    total = gguf_field(first, "split.tensors.count")
    tensors = {}
    for i, path in enumerate(paths):
        reader = first if i == 0 else open_gguf(path)
        if (gguf_field(reader, "split.count", 1) != count
                or gguf_field(reader, "split.no", 0) != i
                or gguf_field(reader, "split.tensors.count") != total
                or gguf_field(reader, "general.architecture", "qwen4exp") != "qwen4exp"):
            raise ValueError(f"Incompatible GGUF shard: {path}")
        end = reader.data_offset
        for tensor in sorted(reader.tensors, key=lambda tensor: tensor.data_offset):
            if tensor.name in tensors or tensor.data_offset < end:
                raise ValueError(f"Duplicate or overlapping tensor: {tensor.name} in {path}")
            tensors[tensor.name] = path, tensor
            end = tensor.data_offset + tensor.n_bytes
    if count > 1 and total != len(tensors):
        raise ValueError(f"Expected {total} GGUF tensors across {count} shards, found {len(tensors)}")
    return paths, tensors


class GgmlQuantizer:
    def __init__(self, library):
        lib = ctypes.CDLL(str(library))
        self.requires_imatrix = lib.ggml_quantize_requires_imatrix
        self.requires_imatrix.argtypes = [ctypes.c_int]
        self.requires_imatrix.restype = ctypes.c_bool
        self.chunk = lib.ggml_quantize_chunk
        self.chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        self.chunk.restype = ctypes.c_size_t
        self.block_size = lib.ggml_blck_size
        self.block_size.argtypes = [ctypes.c_int]
        self.block_size.restype = ctypes.c_int64
        self.type_size = lib.ggml_type_size
        self.type_size.argtypes = [ctypes.c_int]
        self.type_size.restype = ctypes.c_size_t

    def encode(self, matrix, target, expert):
        weights = target.imatrix[expert] if target.imatrix is not None else None
        packed = np.empty(target.stride, dtype=np.uint8)
        rows, width = matrix.shape
        size = self.chunk(target.tensor.tensor_type, matrix.ctypes.data, packed.ctypes.data,
                          0, rows, width, weights.ctypes.data if weights is not None else None)
        if size != target.stride:
            raise ValueError(f"Requantized tensor changed size: {target.tensor.name}")
        return packed


@dataclass
class GgufTarget:
    path: Path
    tensor: "ReaderTensor"
    basis: mx.array
    strength: float
    imatrix: np.ndarray | None

    @property
    def experts(self):
        return int(self.tensor.shape[2]) if len(self.tensor.shape) == 3 else 1

    @property
    def stride(self):
        return self.tensor.n_bytes // self.experts


def gguf_importance(tensors, name, width, experts):
    sums = tensors.get(name + ".in_sum2")
    counts = tensors.get(name + ".counts")
    if sums is None and counts is None:
        return None
    if (sums is None or counts is None or sums.tensor_type.name != "F32" or counts.tensor_type.name != "F32"
            or sums.n_elements != experts * width or counts.n_elements != experts
            or sums.shape[0] != width):
        raise ValueError(f"Incompatible imatrix layout: {name}")
    sums = sums.data.reshape(experts, width)
    counts = counts.data.reshape(experts, 1)
    if not np.isfinite(sums).all() or not np.isfinite(counts).all() or (sums < 0).any() or (counts < 0).any():
        raise ValueError(f"Invalid imatrix values: {name}")
    # Match llama-quantize's GGUF imatrix normalization for each expert.
    return np.divide(sums, counts, out=np.ones((experts, width), dtype=np.float32), where=counts > 0)


def gguf_targets(tensors, edits, quantizer, imatrix):
    plan = []
    for source_name, basis, strength in edits:
        layer, projection = source_name.removeprefix("model.language_model.layers.").split(".", 1)
        gguf_name, shape = GGUF_PROJECTIONS[projection]
        name = f"blk.{int(layer)}.{gguf_name}.weight"
        if name not in tensors:
            raise ValueError(f"Missing GGUF edit target: {name}")
        path, tensor = tensors[name]
        if tuple(tensor.shape) != shape or basis.shape != (shape[1], 2) or strength != 1.5:
            raise ValueError(f"Incompatible GGUF tensor layout: {name}")
        qtype = tensor.tensor_type
        if qtype.name not in GGUF_EDIT_TYPES:
            raise ValueError(f"Unsupported GGUF edit type {qtype.name} for {name}")
        block = quantizer.block_size(qtype)
        if block <= 0 or shape[0] % block or (
                tensor.n_elements // block * quantizer.type_size(qtype) != tensor.n_bytes):
            raise ValueError(f"GGML library and GGUF disagree on the size of {name}")
        weights = gguf_importance(imatrix, name, shape[0], shape[2] if len(shape) == 3 else 1)
        if weights is None and quantizer.requires_imatrix(qtype):
            raise ValueError(f"{name} ({qtype.name}) needs its original GGUF --imatrix")
        plan.append(GgufTarget(path, tensor, basis, strength, weights))
    return plan


def edit_gguf_matrix(target, expert, quantizer):
    from gguf import dequantize

    tensor = target.tensor
    packed = tensor.data[expert] if tensor.data.ndim == 3 else tensor.data
    original = mx.array(dequantize(packed, tensor.tensor_type))
    # For ssm_out, the GGUF converter permutes columns. The edit acts on rows.
    matrix = np.ascontiguousarray(apply_edit(original, target.basis, target.strength), dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite weights in {tensor.name}, expert {expert}")
    return quantizer.encode(matrix, target, expert)


def convert_gguf(source, edit, output, library, imatrix_path):
    mx.set_default_device(mx.cpu)
    edits = load_edits(edit)
    paths, tensors = gguf_checkpoint(source)
    quantizer = GgmlQuantizer(library)
    imatrix = {}
    if imatrix_path is not None:
        reader = open_gguf(imatrix_path)
        if gguf_field(reader, "general.type") != "imatrix":
            raise ValueError("Expected a GGUF importance matrix")
        imatrix = {tensor.name: tensor for tensor in reader.tensors}
    plan = gguf_targets(tensors, edits, quantizer, imatrix)
    if output is None:
        checked = set()
        for target in plan:
            kind = (target.tensor.name.split(".")[2], target.tensor.tensor_type)
            if kind not in checked:
                edit_gguf_matrix(target, 0, quantizer)
                checked.add(kind)
        print(f"Verified {len(plan)} GGUF target layouts in {len(paths)} file(s) and "
              f"requantized {len(checked)} sample matrices")
        return

    single = len(paths) == 1
    if os.path.lexists(output) or (single and output.suffix.lower() != ".gguf"):
        raise ValueError("Choose a new .gguf file for single input, or a new directory for split input")
    devices = {path: path.stat().st_dev for path in paths}
    output_device = output.parent.stat().st_dev
    edited_paths = {target.path for target in plan}
    required = sum(path.stat().st_size for path in paths if devices[path] != output_device)
    required += sum(target.tensor.n_bytes for target in plan if devices[target.path] == output_device)
    if shutil.disk_usage(output.parent).free < required + 128 * 1024**2:
        raise OSError(f"Insufficient free space for {required:,} bytes of model data")

    libc = ctypes.CDLL(None, use_errno=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".gguf-edit-") as tmp:
        stage = Path(tmp) / "weights"
        stage.mkdir()
        for path in paths:
            dest = stage / path.name
            copy_checkpoint_file(libc, path.resolve(), dest, devices[path] == output_device)
            if path in edited_paths:
                # APFS clones inherit the source's permissions, including read-only model caches.
                dest.chmod(stat.S_IMODE(dest.stat().st_mode) | stat.S_IWUSR)
        for target in plan:
            print(f"Editing {target.tensor.name} ({target.tensor.tensor_type.name})", flush=True)
            with (stage / target.path.name).open("r+b") as file:
                for expert in range(target.experts):
                    data = edit_gguf_matrix(target, expert, quantizer)
                    offset = target.tensor.data_offset + expert * target.stride
                    if os.pwrite(file.fileno(), data, offset) != len(data):
                        raise OSError(f"Incomplete GGUF tensor write: {target.tensor.name}")
        publish_checkpoint(libc, stage / paths[0].name if single else stage, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("weights"),
                        help="original MLX directory, GGUF file, or first GGUF shard")
    parser.add_argument("--edit", type=Path, required=True, help="pinned OpenUncensored edit.safetensors")
    parser.add_argument("--output", type=Path,
                        help="new file for a single GGUF, new directory otherwise; omit for a read-only check")
    parser.add_argument("--ggml-library", type=Path, help="llama.cpp libggml-base.dylib for GGUF")
    parser.add_argument("--imatrix", type=Path, help="optional GGUF importance matrix for requantization")
    args = parser.parse_args()
    model = args.model.expanduser().absolute()
    edit = args.edit.expanduser().resolve()
    output = args.output.expanduser().absolute() if args.output else None
    try:
        if not model.is_dir() and model.suffix.lower() == ".gguf":
            if args.ggml_library is None:
                parser.error("--ggml-library is required for GGUF")
            convert_gguf(model, edit, output, args.ggml_library.expanduser().resolve(),
                         args.imatrix.expanduser() if args.imatrix else None)
        else:
            if args.ggml_library is not None or args.imatrix is not None:
                parser.error("--ggml-library and --imatrix are for GGUF input")
            convert(model.resolve(), edit, output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
