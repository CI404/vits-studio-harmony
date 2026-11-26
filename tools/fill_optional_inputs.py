"""Fill in empty optional node inputs so MindSpore Lite's ONNX parser stops seeing
blank names.

The VITS text2mel export has 52 `Pad` nodes whose optional `constant_value` input is
the empty string, plus one `Clip` with an empty `max`.  The converter logs
"CheckOnnxModel] Cannot find input: " for each of them and the resulting .ms exposes
no usable inputs at runtime.  ONNX itself allows blank optional inputs, so we replace
each one with a real Constant node of the right dtype.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

NP_OF = {
    TensorProto.FLOAT: np.float32,
    TensorProto.FLOAT16: np.float16,
    TensorProto.DOUBLE: np.float64,
    TensorProto.INT64: np.int64,
    TensorProto.INT32: np.int32,
    TensorProto.INT8: np.int8,
    TensorProto.UINT8: np.uint8,
    TensorProto.BOOL: np.bool_,
}


def main(src, dst, dump_only='0'):
    m = onnx.load(src)
    inferred = onnx.shape_inference.infer_shapes(m)

    dtype = {}
    for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
        dtype[v.name] = v.type.tensor_type.elem_type
    for init in inferred.graph.initializer:
        dtype[init.name] = init.data_type

    g = m.graph
    added = []
    filled = 0
    for n in g.node:
        for k, nm in enumerate(n.input):
            if nm != '':
                continue
            filled += 1
            src_elem = dtype.get(n.input[0], TensorProto.FLOAT)
            tag = f'__optfill_{n.name.replace("/", "_")}_{k}'
            if n.op_type == 'Clip' and k == 2:
                val = np.inf
            else:
                val = 0
            npdt = NP_OF.get(src_elem, np.float32)
            arr = np.array(val, dtype=npdt)
            init = numpy_helper.from_array(arr, name=tag)
            g.initializer.append(init)
            n.input[k] = tag
            added.append((n.op_type, n.name, k, src_elem))

    print(f'filled {filled} empty optional inputs')
    for a in added[:5]:
        print('  ', a)

    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print('saved', dst)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:]))
