#!/usr/bin/env python3
"""Per-flow TCP loss GE params from MAWI pcaps. v3: seq-wrap fix
(me-end > 2^31 = wrap, reset not retrans) + per-flow P pairs + median/quartiles."""
import gzip
import statistics as st
import struct
import sys

SYN, FIN, RST = 0x02, 0x01, 0x04
WRAP = 1 << 31


def iter_packets(path):
    f = gzip.open(path, 'rb') if path.endswith('.gz') else open(path, 'rb')
    gh = f.read(24)
    magic = gh[:4]
    end = '<' if magic in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1') else '>'
    while True:
        ph = f.read(16)
        if len(ph) < 16:
            break
        _s, _u, caplen, _o = struct.unpack(end + 'IIII', ph)
        data = f.read(caplen)
        if len(data) < caplen:
            break
        yield data


def parse_tcp(data):
    if len(data) < 14:
        return None
    et = struct.unpack('!H', data[12:14])[0]
    off = 14
    if et == 0x8100:
        if len(data) < 18:
            return None
        et = struct.unpack('!H', data[16:18])[0]
        off = 18
    if et != 0x0800:
        return None
    ip = data[off:]
    if len(ip) < 20 or (ip[0] >> 4) != 4:
        return None
    ihl = (ip[0] & 0xF) * 4
    total_len = struct.unpack('!H', ip[2:4])[0]
    if ip[9] != 6 or len(ip) < ihl + 20:
        return None
    tcp = ip[ihl:]
    sport, dport, seq = struct.unpack('!HHI', tcp[:8])
    flags = tcp[13]
    doff = (tcp[12] >> 4) * 4
    payload = max(0, total_len - ihl - doff)
    return (ip[12:16], sport, ip[16:20], dport), seq, flags, payload


def main():
    path = sys.argv[1]
    min_pkts = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    max_end = {}
    st_c, st_l, n_data, n_loss = {}, {}, {}, {}
    runs_c, runs_l = {}, {}
    n_wraps = 0
    for data in iter_packets(path):
        r = parse_tcp(data)
        if r is None:
            continue
        key, seq, flags, payload = r
        if payload <= 0 or flags & (SYN | RST | FIN):
            continue
        n_data[key] = n_data.get(key, 0) + 1
        end = seq + payload
        me = max_end.get(key, 0)
        if me > 0 and me - end > WRAP:
            n_wraps += 1
            max_end[key] = end
            me = 0
        if me > 0 and end <= me:
            if st_c.get(key, 0) > 0:
                runs_c.setdefault(key, []).append(st_c[key])
                st_c[key] = 0
            st_l[key] = st_l.get(key, 0) + 1
            n_loss[key] = n_loss.get(key, 0) + 1
        else:
            if st_l.get(key, 0) > 0:
                runs_l.setdefault(key, []).append(st_l[key])
                st_l[key] = 0
            st_c[key] = st_c.get(key, 0) + 1
            if end > me:
                max_end[key] = end
    p_c2l, p_l2c = [], []
    for k, nd in n_data.items():
        if nd < min_pkts:
            continue
        rc = runs_c.get(k, []) + ([st_c[k]] if st_c.get(k, 0) > 0 else [])
        rl = runs_l.get(k, []) + ([st_l[k]] if st_l.get(k, 0) > 0 else [])
        if not rc or not rl or n_loss.get(k, 0) == 0:
            continue
        p_c2l.append(1.0 / st.mean(rc))
        p_l2c.append(1.0 / st.mean(rl))
    def q(v):
        v = sorted(v)
        return f'median={st.median(v):.5f} q25={v[len(v)//4]:.5f} q75={v[3*len(v)//4]:.5f} n={len(v)}'
    print(f'file: {path} min_pkts={min_pkts} wrap-fixes={n_wraps}')
    print(f'flows with both runs: {len(p_c2l)}')
    print(f'P(clean->loss): {q(p_c2l)}')
    print(f'P(loss->clean): {q(p_l2c)}')


if __name__ == '__main__':
    main()
