import struct, sys


def pe_exports(path):
    with open(path, 'rb') as f:
        data = f.read()
    e_lfanew = struct.unpack_from('<I', data, 0x3C)[0]
    coff = e_lfanew + 4
    num_sections = struct.unpack_from('<H', data, coff + 2)[0]
    size_opt = struct.unpack_from('<H', data, coff + 16)[0]
    opt = coff + 20
    magic = struct.unpack_from('<H', data, opt)[0]
    plus = magic == 0x20b
    dd_off = opt + (112 if plus else 96)
    dirs = []
    for i in range(16):
        rva, size = struct.unpack_from('<II', data, dd_off + i * 8)
        dirs.append((rva, size))
    sec_off = opt + size_opt
    sections = []
    for i in range(num_sections):
        o = sec_off + i * 40
        vsize, vaddr, rawsize, rawptr = struct.unpack_from('<IIII', data, o + 8)
        sections.append((vaddr, vsize, rawptr, rawsize))

    def rva2off(rva):
        for vaddr, vsize, rawptr, rawsize in sections:
            if vaddr <= rva < vaddr + max(vsize, rawsize):
                return rawptr + (rva - vaddr)
        return None

    exp_rva, exp_size = dirs[0]
    if not exp_rva:
        return []
    off = rva2off(exp_rva)
    (num_funcs, num_names, names_rva) = struct.unpack_from('<III', data, off + 20)
    names_off = rva2off(names_rva)
    out = []
    for i in range(num_names):
        nrva = struct.unpack_from('<I', data, names_off + i * 4)[0]
        no = rva2off(nrva)
        end = data.index(b'\0', no)
        out.append(data[no:end].decode('latin1'))
    return out


if __name__ == '__main__':
    pat = sys.argv[2] if len(sys.argv) > 2 else ''
    ex = pe_exports(sys.argv[1])
    hits = [e for e in ex if pat.lower() in e.lower()]
    print(f'total exports: {len(ex)}, matching {pat!r}: {len(hits)}')
    for h in sorted(hits):
        print(' ', h)
