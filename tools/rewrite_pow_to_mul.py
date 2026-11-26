"""Replace Pow(x, 2) with Mul(x, x).

MindSpore Lite 2.5.0's CPU backend has no kernel for the fused `PowFusion` node that
the ONNX parser emits, so scheduling the text2mel graph fails at
  ScheduleNodeToKernel] FindBackendKernel return nullptr ... type: PowFusion
and the resulting .ms loads but exposes no inputs at runtime.

Every Pow in this VITS export is a square (exponent is a constant 2 / 2.0), and
Mul(x,x) is exactly equivalent for both the int64 relative-position path and the
float32 rational-quadratic-spline path.
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper


def const_values(g):
    out = {}
    for n in g.node:
        if n.op_type == 'Constant':
            for a in n.attribute:
                if a.name == 'value':
                    out[n.output[0]] = numpy_helper.to_array(a.t)
    for init in g.initializer:
        out.setdefault(init.name, numpy_helper.to_array(init))
    return out


def main(src, dst):
    m = onnx.load(src)
    g = m.graph
    consts = const_values(g)

    new_nodes = []
    replaced = 0
    skipped = 0
    for n in g.node:
        if n.op_type != 'Pow':
            new_nodes.append(n)
            continue
        exp = n.input[1]
        val = consts.get(exp)
        is_square = val is not None and np.all(np.asarray(val) == 2)
        if not is_square:
            skipped += 1
            print('  skip (not square):', n.name, 'exp=', (val.tolist() if val is not None else 'dyn'))
            new_nodes.append(n)
            continue
        new_nodes.append(helper.make_node(
            'Mul', [n.input[0], n.input[0]], list(n.output), name=n.name + '_sq'))
        replaced += 1

    del g.node[:]
    g.node.extend(new_nodes)

    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f'replaced {replaced} Pow->Mul, skipped {skipped}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
