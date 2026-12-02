"""Apple Silicon CoreML için ONNX grafik optimizatörü (CPU↔ANE geçişlerini ve bölümlemeyi azaltır)."""

import hashlib
import logging
from pathlib import Path
import platform
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("FaceForge.CoreMLOptimizer")

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
DEFAULT_CACHE_DIR = Path.home() / "Library" / "Caches" / "FaceForgeStudio" / "onnx_coreml"


def _unique_name(used: set, prefix: str) -> str:
    idx = 0
    while f"{prefix}_{idx}" in used:
        idx += 1
    name = f"{prefix}_{idx}"
    used.add(name)
    return name


def _collect_used_names(graph) -> set:
    names = {i.name for i in graph.input} | {o.name for o in graph.output} | {i.name for i in graph.initializer}
    for n in graph.node:
        names.update(n.input)
        names.update(n.output)
    return names


def _fold_shape_gather(model, input_shape: Optional[Tuple[int, ...]]) -> bool:
    """Bilinen girdi boyutu verildiğinde Shape -> Gather dinamik zincirlerini sabit tensöre katlar."""
    if input_shape is None:
        return False

    from onnx import numpy_helper, shape_inference

    graph = model.graph
    if not graph.input:
        return False

    inp = graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    for i, size in enumerate(input_shape):
        if i < len(dims) and int(size) > 0:
            dims[i].dim_value = int(size)

    try:
        inferred = shape_inference.infer_shapes(model)
    except Exception:
        return False

    value_shapes: Dict[str, List[Optional[int]]] = {}
    for vi in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
        if not vi.type.tensor_type.HasField("shape"):
            continue
        shape_dims = vi.type.tensor_type.shape.dim
        value_shapes[vi.name] = [int(d.dim_value) if d.dim_value > 0 else None for d in shape_dims]

    inits = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    consumers: Dict[str, List] = {}
    for node in graph.node:
        for inp_name in node.input:
            if inp_name:
                consumers.setdefault(inp_name, []).append(node)
    graph_outputs = {o.name for o in graph.output}

    shape_constants: Dict[str, np.ndarray] = {}
    for node in graph.node:
        if node.op_type == "Shape" and node.input and node.output:
            known = value_shapes.get(node.input[0])
            if known and all(isinstance(d, int) and d > 0 for d in known):
                shape_constants[node.output[0]] = np.array(known, dtype=np.int64)

    if not shape_constants:
        return False

    gather_constants: Dict[str, np.ndarray] = {}
    gather_remove_ids = set()
    for node in graph.node:
        if node.op_type == "Gather" and len(node.input) >= 2 and node.input[0] in shape_constants:
            idx_arr = inits.get(node.input[1])
            if idx_arr is None or idx_arr.size != 1:
                continue
            axis = 0
            for attr in node.attribute:
                if attr.name == "axis":
                    axis = int(attr.i)
            if axis != 0:
                continue
            val = shape_constants[node.input[0]][int(idx_arr.reshape(-1)[0])]
            # Scalar Gather ise 0-D kalsın; rank-1 ise [val]
            out_arr = np.array(int(val), dtype=np.int64) if idx_arr.ndim == 0 else np.array([int(val)], dtype=np.int64)
            gather_constants[node.output[0]] = out_arr
            gather_remove_ids.add(id(node))

    if not gather_constants:
        return False

    shape_remove_ids = set()
    for node in graph.node:
        if node.op_type == "Shape" and node.output[0] in shape_constants:
            out_name = node.output[0]
            if out_name in graph_outputs:
                continue
            node_consumers = consumers.get(out_name, [])
            if all(id(c) in gather_remove_ids for c in node_consumers):
                shape_remove_ids.add(id(node))

    remove_ids = gather_remove_ids | shape_remove_ids
    kept = [n for n in graph.node if id(n) not in remove_ids]
    del graph.node[:]
    graph.node.extend(kept)

    for out_name, arr in gather_constants.items():
        graph.initializer.append(numpy_helper.from_array(arr, name=out_name))

    return True


def _decompose_reflect_pad(model) -> bool:
    """CoreML'in desteklemediği Pad(mode='reflect') düğümlerini Slice + Concat zincirine ayırır."""
    from onnx import helper, numpy_helper

    graph = model.graph
    inits = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    used = _collect_used_names(graph)
    new_nodes = []
    changed = False

    for node in graph.node:
        if node.op_type != "Pad":
            new_nodes.append(node)
            continue

        mode = "constant"
        pads_attr = None
        for attr in node.attribute:
            if attr.name == "mode":
                mode = attr.s.decode("utf-8", errors="ignore")
            elif attr.name == "pads":
                pads_attr = list(attr.ints)

        if mode != "reflect":
            new_nodes.append(node)
            continue

        pads = pads_attr
        if pads is None and len(node.input) >= 2 and node.input[1] in inits:
            pads = [int(x) for x in inits[node.input[1]].ravel()]

        if not pads or len(pads) % 2 != 0:
            new_nodes.append(node)
            continue

        rank = len(pads) // 2
        if any(p < 0 for p in pads) or all(p == 0 for p in pads):
            new_nodes.append(node)
            continue

        changed = True
        cur_name = node.input[0]
        generated_nodes = []
        active_axes = [(ax, pads[ax], pads[ax + rank]) for ax in range(rank) if pads[ax] > 0 or pads[ax + rank] > 0]

        for step_idx, (ax, p_before, p_after) in enumerate(active_axes):
            parts: List[str] = []
            axes_init_name = _unique_name(used, f"{node.name or 'pad'}_ax{ax}")
            graph.initializer.append(numpy_helper.from_array(np.array([ax], dtype=np.int64), name=axes_init_name))
            step_init_name = _unique_name(used, f"{node.name or 'pad'}_step{ax}")
            graph.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), name=step_init_name))

            for offset in range(p_before, 0, -1):
                st_n = _unique_name(used, f"{node.name or 'pad'}_bs{ax}_{offset}")
                en_n = _unique_name(used, f"{node.name or 'pad'}_be{ax}_{offset}")
                sl_out = _unique_name(used, f"{node.name or 'pad'}_bo{ax}_{offset}")
                graph.initializer.append(numpy_helper.from_array(np.array([offset], dtype=np.int64), name=st_n))
                graph.initializer.append(numpy_helper.from_array(np.array([offset + 1], dtype=np.int64), name=en_n))
                generated_nodes.append(
                    helper.make_node("Slice", inputs=[cur_name, st_n, en_n, axes_init_name, step_init_name], outputs=[sl_out])
                )
                parts.append(sl_out)

            parts.append(cur_name)

            for offset in range(1, p_after + 1):
                start_idx = -(offset + 1)
                end_idx = -offset
                st_n = _unique_name(used, f"{node.name or 'pad'}_as{ax}_{offset}")
                en_n = _unique_name(used, f"{node.name or 'pad'}_ae{ax}_{offset}")
                sl_out = _unique_name(used, f"{node.name or 'pad'}_ao{ax}_{offset}")
                graph.initializer.append(numpy_helper.from_array(np.array([start_idx], dtype=np.int64), name=st_n))
                graph.initializer.append(numpy_helper.from_array(np.array([end_idx], dtype=np.int64), name=en_n))
                generated_nodes.append(
                    helper.make_node("Slice", inputs=[cur_name, st_n, en_n, axes_init_name, step_init_name], outputs=[sl_out])
                )
                parts.append(sl_out)

            is_last_ax = step_idx == (len(active_axes) - 1)
            next_name = node.output[0] if is_last_ax else _unique_name(used, f"{node.name or 'pad'}_cat{ax}")
            generated_nodes.append(helper.make_node("Concat", inputs=parts, outputs=[next_name], axis=ax))
            cur_name = next_name

        new_nodes.extend(generated_nodes if generated_nodes else [node])

    if changed:
        del graph.node[:]
        graph.node.extend(new_nodes)
    return changed


def _decompose_split(model) -> bool:
    """2-yollu Split düğümlerini CoreML uyumlu Slice çiftlerine çevirir."""
    from onnx import helper, numpy_helper, shape_inference

    graph = model.graph
    if not any(n.op_type == "Split" and len(n.output) == 2 for n in graph.node):
        return False

    try:
        inferred = shape_inference.infer_shapes(model)
    except Exception:
        inferred = model

    value_shapes: Dict[str, List[Optional[int]]] = {}
    for vi in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
        if not vi.type.tensor_type.HasField("shape"):
            continue
        value_shapes[vi.name] = [int(d.dim_value) if d.dim_value > 0 else None for d in vi.type.tensor_type.shape.dim]

    inits = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    used = _collect_used_names(graph)
    new_nodes = []
    changed = False

    for node in graph.node:
        if node.op_type != "Split" or len(node.output) != 2:
            new_nodes.append(node)
            continue

        axis = 0
        split_sizes = None
        for attr in node.attribute:
            if attr.name == "axis":
                axis = int(attr.i)
            elif attr.name == "split":
                split_sizes = [int(x) for x in attr.ints]

        if split_sizes is None and len(node.input) >= 2 and node.input[1] in inits:
            split_sizes = [int(x) for x in inits[node.input[1]].ravel()]

        if split_sizes is None:
            shp = value_shapes.get(node.input[0])
            if shp:
                norm_ax = axis if axis >= 0 else axis + len(shp)
                if 0 <= norm_ax < len(shp) and isinstance(shp[norm_ax], int):
                    total_dim = shp[norm_ax]
                    half = total_dim // 2
                    split_sizes = [half, total_dim - half]

        if not split_sizes or len(split_sizes) != 2:
            new_nodes.append(node)
            continue

        s0, s1 = int(split_sizes[0]), int(split_sizes[1])
        ax_n = _unique_name(used, f"{node.name or 'split'}_ax")
        st0_n = _unique_name(used, f"{node.name or 'split'}_s0")
        en0_n = _unique_name(used, f"{node.name or 'split'}_e0")
        st1_n = _unique_name(used, f"{node.name or 'split'}_s1")
        en1_n = _unique_name(used, f"{node.name or 'split'}_e1")

        graph.initializer.append(numpy_helper.from_array(np.array([axis], dtype=np.int64), name=ax_n))
        graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name=st0_n))
        graph.initializer.append(numpy_helper.from_array(np.array([s0], dtype=np.int64), name=en0_n))
        graph.initializer.append(numpy_helper.from_array(np.array([s0], dtype=np.int64), name=st1_n))
        graph.initializer.append(numpy_helper.from_array(np.array([s0 + s1], dtype=np.int64), name=en1_n))

        new_nodes.append(helper.make_node("Slice", inputs=[node.input[0], st0_n, en0_n, ax_n], outputs=[node.output[0]]))
        new_nodes.append(helper.make_node("Slice", inputs=[node.input[0], st1_n, en1_n, ax_n], outputs=[node.output[1]]))
        changed = True

    if changed:
        del graph.node[:]
        graph.node.extend(new_nodes)
    return changed


def _widen_scalar_gather(model) -> bool:
    """Rank-0 skaler indeksli Gather düğümlerini CoreML uyumlu [1] + Squeeze biçimine genişletir."""
    from onnx import helper, numpy_helper

    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}
    used = _collect_used_names(graph)

    consumers: Dict[str, int] = {}
    for node in graph.node:
        for inp_name in node.input:
            if inp_name:
                consumers[inp_name] = consumers.get(inp_name, 0) + 1

    new_nodes = []
    changed = False

    for node in graph.node:
        if node.op_type != "Gather" or len(node.input) < 2:
            new_nodes.append(node)
            continue

        idx_name = node.input[1]
        idx_init = init_map.get(idx_name)
        if idx_init is None:
            new_nodes.append(node)
            continue

        arr = numpy_helper.to_array(idx_init)
        if arr.ndim != 0 or consumers.get(idx_name, 0) != 1:
            new_nodes.append(node)
            continue

        axis = 0
        for attr in node.attribute:
            if attr.name == "axis":
                axis = int(attr.i)

        wide_idx_name = _unique_name(used, f"{node.name or 'gather'}_idx1d")
        wide_out_name = _unique_name(used, f"{node.name or 'gather'}_out1d")
        sq_axes_name = _unique_name(used, f"{node.name or 'gather'}_sqax")

        graph.initializer.append(numpy_helper.from_array(arr.reshape(1).astype(np.int64), name=wide_idx_name))
        graph.initializer.append(numpy_helper.from_array(np.array([axis], dtype=np.int64), name=sq_axes_name))

        gather_node = helper.make_node(
            "Gather",
            inputs=[node.input[0], wide_idx_name],
            outputs=[wide_out_name],
            axis=axis,
        )
        # Squeeze opset 11 (attribute axes) vs opset 13+ (input axes)
        opset = max((imp.version for imp in model.opset_import if imp.domain in ("", "ai.onnx")), default=13)
        if opset >= 13:
            squeeze_node = helper.make_node("Squeeze", inputs=[wide_out_name, sq_axes_name], outputs=[node.output[0]])
        else:
            squeeze_node = helper.make_node("Squeeze", inputs=[wide_out_name], outputs=[node.output[0]], axes=[axis])

        new_nodes.extend([gather_node, squeeze_node])
        changed = True

    if changed:
        del graph.node[:]
        graph.node.extend(new_nodes)
    return changed


def _preserve_emap_last(model, orig_last_init_name: Optional[str]) -> None:
    """INSwapper uyumluluğu için orijinal (512, 512) emap initializer'ının sonda kalmasını sağlar."""
    if not orig_last_init_name:
        return
    inits = list(model.graph.initializer)
    target_idx = next((i for i, init in enumerate(inits) if init.name == orig_last_init_name), None)
    if target_idx is not None and target_idx != len(inits) - 1:
        item = inits.pop(target_idx)
        inits.append(item)
        del model.graph.initializer[:]
        model.graph.initializer.extend(inits)


def optimize_onnx_for_coreml(
    model_path: str,
    input_shape: Optional[Tuple[int, ...]] = None,
    cache_dir: Optional[Path] = None,
) -> str:
    """Paylaşımlı kaynak modele dokunmadan CoreML için optimize edilmiş önbellek ONNX yolunu döndürür."""
    if not IS_APPLE_SILICON:
        return model_path

    src = Path(model_path)
    if not src.is_file():
        return model_path

    out_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        stat = src.stat()
        key_seed = f"{src.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{input_shape}"
        digest = hashlib.sha256(key_seed.encode("utf-8")).hexdigest()[:12]
        shape_tag = ("_" + "x".join(str(d) for d in input_shape)) if input_shape else ""
        cached_path = out_dir / f"{src.stem}_{digest}{shape_tag}_coreml.onnx"
        if cached_path.is_file() and cached_path.stat().st_size > 0:
            return str(cached_path)
    except Exception:
        return model_path

    try:
        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(src))
        orig_last_name: Optional[str] = None
        if model.graph.initializer:
            last_init = model.graph.initializer[-1]
            arr = numpy_helper.to_array(last_init)
            if arr.shape == (512, 512):
                orig_last_name = last_init.name

        changed = False
        if _fold_shape_gather(model, input_shape):
            changed = True
        if _decompose_reflect_pad(model):
            changed = True
        if _decompose_split(model):
            changed = True
        if _widen_scalar_gather(model):
            changed = True

        if not changed:
            return model_path

        _preserve_emap_last(model, orig_last_name)
        tmp_path = cached_path.with_suffix(".tmp.onnx")
        onnx.save(model, str(tmp_path))
        tmp_path.replace(cached_path)
        logger.info("CoreML grafik optimizasyonu önbelleklendi: %s", cached_path.name)
        return str(cached_path)
    except Exception as err:
        logger.warning("CoreML optimizasyonu atlandı (%s): %s", src.name, err)
        return model_path
