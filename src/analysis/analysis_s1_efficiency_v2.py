"""
Latency / throughput of the nine masked models, more robust version of analysis_s1_efficiency.py.
The GPU is shared with other jobs and cannot be reserved, so instead of one mean the timing is repeated:
3 interleaved sessions x 200 timed single-image runs (batch 1) and 3 x 30 runs of batch 32 per model, after warm-up.
Reported: median and interquartile range of all 600 single-image latencies, 5th percentile (close to the uncontended
latency), 95th percentile, and the median throughput at batch 32. fp32, no cudnn autotuning, same protocol as before.
Writes OUTPUT/analiz_cache/s1_efficiency_v2.json
"""
import os, sys, json, time, subprocess
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, torch, timm
from thop import profile

AC = os.path.join(os.environ.get("PE_BASE_DIR", os.getcwd()), "OUTPUT", "analiz_cache")
CFG = [("efficientnet_b0", "efficientnet_b0", {}, 512), ("resnet50", "resnet50", {}, 512), ("densenet121", "densenet121", {}, 512),
       ("efficientnetv2_s", "tf_efficientnetv2_s.in21k_ft_in1k", {}, 512),
       ("swin_tiny_224", "swin_tiny_patch4_window7_224", {}, 224), ("focalnet_small_224", "focalnet_small_srf.ms_in1k", {}, 224),
       ("swin_tiny_512", "swin_tiny_patch4_window7_224", dict(img_size=512, window_size=8), 512),
       ("focalnet_small_512", "focalnet_small_srf.ms_in1k", {}, 512),
       ("convnext_small", "convnext_small", {}, 512)]
dev = torch.device("cuda:0")


def gpu_util():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]).split()[0])
    except Exception:
        return -1


models, info = {}, {}
for key, name, kw, size in CFG:
    m = timm.create_model(name, pretrained=False, in_chans=3, num_classes=1, **kw).to(dev).eval()
    npar = sum(p.numel() for p in m.parameters())
    try:
        macs, _ = profile(m, inputs=(torch.randn(1, 3, size, size).to(dev),), verbose=False); gf = macs * 2 / 1e9
    except Exception as e:
        print("thop failed", key, e); gf = None
    models[key] = m; info[key] = dict(size=size, params_M=npar / 1e6, gflops=gf, lat=[], fps=[])
util = []
for sess in range(3):
    for key, m in models.items():
        size = info[key]["size"]
        x1 = torch.randn(1, 3, size, size).to(dev); x32 = torch.randn(32, 3, size, size).to(dev)
        util.append(gpu_util())
        with torch.no_grad():
            for _ in range(20): m(x1)
            for _ in range(200):
                torch.cuda.synchronize(); t0 = time.time(); m(x1); torch.cuda.synchronize(); info[key]["lat"].append((time.time() - t0) * 1000)
            for _ in range(5): m(x32)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(30): m(x32)
            torch.cuda.synchronize(); info[key]["fps"].append(32 * 30 / (time.time() - t0))
    print("session", sess, "done; GPU util samples", util[-9:], flush=True)
res = {}
for key, d in info.items():
    t = np.array(d.pop("lat")); f = d.pop("fps")
    res[key] = dict(d, lat_median=float(np.median(t)), lat_q1=float(np.percentile(t, 25)), lat_q3=float(np.percentile(t, 75)),
                    lat_p5=float(np.percentile(t, 5)), lat_p95=float(np.percentile(t, 95)), fps32_median=float(np.median(f)),
                    fps32_all=[float(x) for x in f])
    print(key, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in res[key].items() if a != "fps32_all"}, flush=True)
res["_gpu_util_samples"] = util
json.dump(res, open(os.path.join(AC, "s1_efficiency_v2.json"), "w"), indent=1)
print("EFF2 DONE")
