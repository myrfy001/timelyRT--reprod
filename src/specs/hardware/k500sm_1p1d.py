"""Hardware spec: 2x Hygon DCU K500SM_AI 1P1D Prefill-Decode Disaggregation."""

import timely


@timely.hardware(role="1p1d")
def k500sm_1p1d():
    device_name = "K500SM_AI"
    arch = "gfx928"
    num_cus = 120
    wavefront_size = 64
    hbm_gb = 64
    hbm_bw_gbps = 746.43
    bf16_tflops = 97.11
    cu_mask_supported = True
    hip_graph_supported = True
    mesh = timely.DeviceMesh(2, topology="pcie", link_bw_gbps=13.46, link_latency_us=59.4)
    sm = timely.ResourcePool("sm", capacity=120)
    bw = timely.ResourcePool("hbm_bw", capacity=746.43)
    timely.ContentionRule(sm, ("compute", "transfer"), "shared")
    timely.ContentionRule(bw, ("compute", "transfer"), "shared")
