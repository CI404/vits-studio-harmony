import sys, struct, os

def read_pe(path):
    with open(path, 'rb') as f:
        data = f.read()
    if data[:2] != b'MZ':
        raise ValueError('not PE')
    e_lfanew = struct.unpack_from('<I', data, 0x3C)[0]
    if data[e_lfanew:e_lfanew+4] != b'PE\0\0':
        raise ValueError('no PE sig')
    coff = e_lfanew + 4
    num_sections = struct.unpack_from('<H', data, coff + 2)[0]
    size_opt = struct.unpack_from('<H', data, coff + 16)[0]
    opt = coff + 20
    magic = struct.unpack_from('<H', data, opt)[0]
    is_pe32plus = (magic == 0x20b)
    # data directories offset
    dd_off = opt + (112 if is_pe32plus else 96)
    num_dd = struct.unpack_from('<I', data, opt + (108 if is_pe32plus else 92))[0]
    dirs = []
    for i in range(num_dd):
        rva, size = struct.unpack_from('<II', data, dd_off + i*8)
        dirs.append((rva, size))
    sec_off = opt + size_opt
    sections = []
    for i in range(num_sections):
        o = sec_off + i*40
        name = data[o:o+8].rstrip(b'\0').decode('latin1')
        vsize, vaddr, rawsize, rawptr = struct.unpack_from('<IIII', data, o+8)
        sections.append((name, vaddr, vsize, rawptr, rawsize))
    def rva2off(rva):
        for name, vaddr, vsize, rawptr, rawsize in sections:
            if vaddr <= rva < vaddr + max(vsize, rawsize):
                return rawptr + (rva - vaddr)
        return None
    imports = []
    if len(dirs) > 1 and dirs[1][0]:
        off = rva2off(dirs[1][0])
        if off is not None:
            i = 0
            while True:
                o = off + i*20
                try:
                    ilt, ts, fwd, name_rva, iat = struct.unpack_from('<IIIII', data, o)
                except struct.error:
                    break
                if name_rva == 0:
                    break
                no = rva2off(name_rva)
                if no is None:
                    break
                end = data.index(b'\0', no)
                dll = data[no:end].decode('latin1')
                imports.append(dll)
                i += 1
                if i > 4096:
                    break
    # delay-load imports
    delayed = []
    if len(dirs) > 13 and dirs[13][0]:
        off = rva2off(dirs[13][0])
        if off is not None:
            i = 0
            while True:
                o = off + i*32
                try:
                    attrs, name_rva = struct.unpack_from('<II', data, o)
                except struct.error:
                    break
                if name_rva == 0:
                    break
                no = rva2off(name_rva)
                if no is None:
                    break
                end = data.index(b'\0', no)
                delayed.append(data[no:end].decode('latin1'))
                i += 1
                if i > 4096:
                    break
    machine = struct.unpack_from('<H', data, coff)[0]
    return imports, delayed, machine

def main():
    targets = sys.argv[1:]
    s32 = 'C:\\Windows\\System32'
    for t in targets:
        try:
            imp, dly, machine = read_pe(t)
        except Exception as e:
            print(f'{os.path.basename(t)}: PARSE FAIL {e}')
            continue
        print(f'== {os.path.basename(t)}  machine=0x{machine:04x}')
        local = os.path.dirname(t)
        for d in imp:
            cand = os.path.join(local, d)
            if os.path.exists(cand):
                print(f'   OK(local)   {d}')
            elif os.path.exists(os.path.join(s32, d)):
                print(f'   OK(sys32)   {d}')
            else:
                print(f'   ** MISSING **  {d}')
        for d in dly:
            print(f'   delay-load: {d}')

main()
