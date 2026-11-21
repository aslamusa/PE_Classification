"""
Parameters, GFLOPs, latency and throughput of all nine masked models (incl. the 512-px transformers),
measured in one session with the protocol of `stage_efficiency` (batch 1: 100 timed runs; batch 32: 20 runs).
The GPU was shared with other jobs, so latency and FPS are indicative only.
"""
import os, sys, json, time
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
res = {}
for key, name, kw, size in CFG:
    m = timm.create_model(name, pretrained=False, in_chans=3, num_classes=1, **kw).to(dev).eval()
    npar = sum(p.numel() for p in m.parameters())
    try:
        macs, _ = profile(m, inputs=(torch.randn(1, 3, size, size).to(dev),), verbose=False); gf = macs * 2 / 1e9
    except Exception as e:
        print("thop failed", key, e); gf = None
    x1 = torch.randn(1, 3, size, size).to(dev)
    with torch.no_grad():
        for _ in range(20): m(x1)
        torch.cuda.synchronize(); ts = []
        for _ in range(100):
            torch.cuda.synchronize(); t0 = time.time(); m(x1); torch.cuda.synchronize(); ts.append((time.time() - t0) * 1000)
        x32 = torch.randn(32, 3, size, size).to(dev)
        for _ in range(5): m(x32)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(20): m(x32)
        torch.cuda.synchronize(); fps = 32 * 20 / (time.time() - t0)
    t = np.array(ts)
    res[key] = dict(size=size, params_M=npar / 1e6, gflops=gf, lat=float(t.mean()), lat_std=float(t.std()), p95=float(np.percentile(t, 95)), fps32=float(fps))
    print(key, res[key], flush=True)
    del m; torch.cuda.empty_cache()
json.dump(res, open(os.path.join(AC, "s1_efficiency.json"), "w"), indent=1)
print("EFF DONE")
