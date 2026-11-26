# 真机 WAV 体检（分段拼接的产物）
#
#   python wav_check.py <wav> [<wav> ...]
#
# 输出：头字段、时长、peak/RMS、削波数、**段间静音块**（≥3308 样本的连续零段）个数与位置。
import sys
import wave
import struct
import math

SIL = 3308  # 150 ms @ 22050


def check(path):
    with open(path, 'rb') as f:
        raw = f.read()
    if len(raw) < 44 or raw[:4] != b'RIFF' or raw[8:12] != b'WAVE':
        print(f'{path}: NOT A WAV')
        return
    riff_size, = struct.unpack('<I', raw[4:8])
    fmt, ch, sr, byte_rate, align, bits = struct.unpack('<HHIIHH', raw[20:36])
    data_size, = struct.unpack('<I', raw[40:44])
    n = data_size // 2
    pcm = struct.unpack('<%dh' % n, raw[44:44 + data_size])
    peak = max(abs(v) for v in pcm) if n else 0
    rms = math.sqrt(sum(v * v for v in pcm) / n) if n else 0
    clip = sum(1 for v in pcm if v >= 32767 or v <= -32768)
    # 连续零段（≥ SIL）→ 段间静音
    blocks = []
    i = 0
    while i < n:
        if pcm[i] == 0:
            j = i
            while j < n and pcm[j] == 0:
                j += 1
            if j - i >= SIL:
                blocks.append((i, j - i))
            i = j
        else:
            i += 1
    print(f'{path}')
    print(f'  bytes={len(raw):,} riff={riff_size + 8:,} data={data_size:,} '
          f'fmt={fmt} ch={ch} sr={sr} bits={bits} byteRate={byte_rate}')
    print(f'  samples={n:,}  duration={n / sr:.3f}s  peak={peak} ({peak / 32768:.4f})  '
          f'rms={rms:.1f} ({rms / 32768:.4f})  clipped={clip}')
    print(f'  silence blocks >= {SIL} samples: {len(blocks)}')
    for (off, ln) in blocks[:40]:
        print(f'    at {off / sr:8.3f}s  len={ln} ({ln / sr * 1000:.1f} ms)')
    if len(blocks) > 40:
        print(f'    … 共 {len(blocks)} 块')


if __name__ == '__main__':
    for p in sys.argv[1:]:
        check(p)
