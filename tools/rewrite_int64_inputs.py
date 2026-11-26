"""Rewrite a VITS graph so int64 boundary inputs become int32 with an internal Cast.

MindSpore Lite's ArkTS binding returns undefined from getInputs() for graphs whose
inputs are int64 (observed on both the x86_64 emulator image and the phone), while
the very same graph with int32 inputs enumerates fine.  We therefore expose int32
inputs and immediately Cast back to int64 so every downstream op keeps its dtype.
"""
import sys
import onnx
from onnx import helper, TensorProto


def rewrite(src: str, dst: str) -> None:
    m = onnx.load(src)
    g = m.graph

    rename = {}
    new_inputs = []
    for inp in g.input:
        elem = inp.type.tensor_type.elem_type
        if elem == TensorProto.INT64:
            old = inp.name
            inner = old + '_i64'
            rename[old] = inner
            ni = onnx.ValueInfoProto()
            ni.CopyFrom(inp)
            ni.type.tensor_type.elem_type = TensorProto.INT32
            new_inputs.append(ni)
        else:
            new_inputs.append(inp)

    # point every existing consumer at the internal int64 name
    for n in g.node:
        for k, nm in enumerate(n.input):
            if nm in rename:
                n.input[k] = rename[nm]

    casts = []
    for old, inner in rename.items():
        casts.append(helper.make_node(
            'Cast', [old], [inner], to=TensorProto.INT64, name=f'cast_in_{old}'))

    outputs = [o.name for o in g.output]
    original_nodes = list(g.node)

    del g.input[:]
    g.input.extend(new_inputs)
    del g.node[:]
    g.node.extend(casts + original_nodes)

    # sanity: no graph output may be an internal name
    for o in outputs:
        assert o not in rename.values(), f'output {o} collides with cast target'

    onnx.checker.check_model(m)
    onnx.save(m, dst)

    mm = onnx.load(dst)
    for i in mm.graph.input:
        tt = i.type.tensor_type
        dims = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in tt.shape.dim]
        print('  in ', i.name, onnx.TensorProto.DataType.Name(tt.elem_type), dims)
    print('saved', dst)


if __name__ == '__main__':
    rewrite(sys.argv[1], sys.argv[2])
