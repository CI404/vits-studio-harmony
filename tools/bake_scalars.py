"""Bake text2mel's two scalar controls into the graph as initializers and drop the
unused y_lengths output, so the model exposes the same 3-in / 3-out signature as
mel2wav (which this device's MindSpore Lite Kit enumerates correctly).
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

NOISE_SCALE_W = 0.8
LENGTH_SCALE = 1.0

BAKE = [
    ('noise_scale_w', NOISE_SCALE_W),
    ('length_scale', LENGTH_SCALE),
]
DROP_OUTPUTS = ['y_lengths']


def main(src, dst):
    m = onnx.load(src)
    g = m.graph

    for name, value in BAKE:
        init = numpy_helper.from_array(np.array([value], dtype=np.float32), name=name)
        g.initializer.append(init)

    keep = [i for i in g.input if i.name not in dict(BAKE)]
    removed = [i.name for i in g.input if i.name in dict(BAKE)]
    del g.input[:]
    g.input.extend(keep)

    outs = [o for o in g.output if o.name not in DROP_OUTPUTS]
    dropped = [o.name for o in g.output if o.name in DROP_OUTPUTS]
    del g.output[:]
    g.output.extend(outs)

    onnx.checker.check_model(m)
    onnx.save(m, dst)

    print('baked initializers:', removed)
    print('dropped outputs   :', dropped)
    mm = onnx.load(dst)
    for i in mm.graph.input:
        tt = i.type.tensor_type
        dims = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in tt.shape.dim]
        print('  in ', i.name, onnx.TensorProto.DataType.Name(tt.elem_type), dims)
    for o in mm.graph.output:
        tt = o.type.tensor_type
        dims = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in tt.shape.dim]
        print('  out', o.name, onnx.TensorProto.DataType.Name(tt.elem_type), dims)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
