"""Hardware spec: 1x Hygon DCU K500SM_AI (64 GiB HBM2e, 120 CUs, gfx928)."""

import timely


@timely.hardware
def k500sm_1x():
    device_name = "K500SM_AI"
    arch = "gfx928"
    num_cus = 120
    wavefront_size = 64
    hbm_gb = 64
    hbm_bw_gbps = 746.43
    bf16_tflops = 97.11
    cu_mask_supported = True
    hip_graph_supported = True
    mesh = timely.DeviceMesh(1, topology="single")
    sm = timely.ResourcePool("sm", capacity=120)
    bw = timely.ResourcePool("hbm_bw", capacity=746.43)
    timely.ContentionRule(sm, ("compute", "comm"), "partition")
    timely.ContentionRule(bw, ("compute", "comm"), "shared")
