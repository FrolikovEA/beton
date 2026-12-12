import re, sys
t = open(sys.argv[1], errors="replace").read()
parts = t.split("Function Name: ")[1:]
rows = []
for p in parts:
    n = p.split("\n", 1)[0].strip()
    b = p[:1500]
    if "rdna_kq_kernelILi23E" in n or "kq23_v2" in n:
        v = re.search(r"VGPRs: (\d+)", b); sp = re.search(r"VGPRs Spill: (\d+)", b); oc = re.search(r"Occupancy \[waves/SIMD\]: (\d+)", b)
        nums = tuple(int(x) for x in re.findall(r"Li(\d+)E", n))
        rows.append(("prod" if "rdna_kq" in n else "v2", nums, v and int(v.group(1)), sp and int(sp.group(1)), oc and int(oc.group(1))))
print("kind  (FMT,NC,UNR | NC,R,UNR)   VGPR spill occupancy(waves/SIMD)")
for r in sorted(rows): print(r)
