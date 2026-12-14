"""Hardware spec: 2x Hygon DCU K500SM_AI over PCIe Gen3 x16 (3-hop NUMA)."""

import timely


@timely.hardware
def k500sm_2x_pcie():
    device_name = "K500SM_AI"
    arch = "gfx928"
    num_cus = 120
    wavefront_size = 64
    hbm_gb = 64
    hbm_bw_gbps = 896.0
    bf16_tflops = 196.0
    gemm_efficiency = 0.49
    hbm_efficiency = 0.83
    cu_mask_supported = True
    hip_graph_supported = True
    mesh = timely.DeviceMesh(2, topology="pcie", link_bw_gbps=13.4, link_latency_us=25.0)
    sm = timely.ResourcePool("sm", capacity=120)
    bw = timely.ResourcePool("hbm_bw", capacity=896.0)
    timely.ContentionRule(sm, ("compute", "comm"), "partition")
    timely.ContentionRule(bw, ("compute", "comm"), "shared")
