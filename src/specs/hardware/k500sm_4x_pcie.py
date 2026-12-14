"""Hardware spec: 4x Hygon DCU K500SM_AI over PCIe Gen3 x16 (4-NUMA)."""

import timely


@timely.hardware
def k500sm_4x_pcie():
    device_name = "K500SM_AI"
    arch = "gfx928"
    num_cus = 120
    wavefront_size = 64
    hbm_gb = 64
    hbm_bw_gbps = 896.0
    bf16_tflops = 196.0
    cu_mask_supported = True
    hip_graph_supported = True
    mesh = timely.DeviceMesh(4, topology="pcie", link_bw_gbps=11.0, link_latency_us=22.0)
    sm = timely.ResourcePool("sm", capacity=120)
    bw = timely.ResourcePool("hbm_bw", capacity=896.0)
    timely.ContentionRule(sm, ("compute", "comm"), "partition")
    timely.ContentionRule(bw, ("compute", "comm"), "shared")
