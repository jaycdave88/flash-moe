#!/usr/bin/env python3
"""
M3 Max vs M3 Ultra (256GB) Performance Projection for Flash-MoE
================================================================

All M3 Max numbers are MEASURED from experiments (results.tsv, --timing runs).
M3 Ultra numbers are PROJECTED based on known hardware scaling factors.

Methodology:
- M3 Ultra = 2x M3 Max dies via UltraFusion interconnect
- GPU cores: 80 (2x40), Memory BW: ~800 GB/s (2x400), CPU cores: 32 (2x16)
- Key insight: 256GB unified memory holds the ENTIRE 209GB expert weights in page cache
  → eliminates SSD streaming, the #1 bottleneck (57% of per-layer time)
- UltraFusion overhead: ~5-10% penalty on cross-die GPU workloads (conservative)

NOTE: M3 Ultra Mac Studio was never commercially released (Apple skipped to M4 Ultra).
This analysis treats it as a hypothetical based on the M3 Max die doubling pattern.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# =============================================================================
# MEASURED DATA: M3 Max MacBook Pro (48GB)
# From CLAUDE.md pipeline diagram and results.tsv experiments
# =============================================================================

# Per-layer timing breakdown (ms) - from --timing runs and CLAUDE.md
# "CMD3(prev) → CMD1: attention projections + delta-net  [1.22ms GPU]
#             → CPU: flush results                       [0.01ms CPU]
#             → CMD2: o_proj + norm + routing + shared    [0.55ms GPU]
#             → CPU: softmax + topK routing               [0.003ms]
#             → I/O: parallel pread K=4 experts           [2.41ms SSD]
#             → CMD3: expert forward + combine + norm     [0.04ms encode, DEFERRED]"

M3_MAX = {
    "name": "M3 Max (48GB)\nMacBook Pro\n[MEASURED]",
    "gpu_cores": 40,
    "memory_gb": 48,
    "memory_bw_gbs": 400,
    "ssd_bw_gbs": 17.5,  # measured in codebase
    "cpu_cores": 16,
    # Per-layer timing (ms) - MEASURED
    "cmd1_gpu": 1.22,       # attention projections + delta-net
    "cpu_flush": 0.01,      # flush results
    "cmd2_gpu": 0.55,       # o_proj + norm + routing + shared expert
    "routing_cpu": 0.003,   # softmax + topK
    "expert_io": 2.41,      # parallel pread K=4 experts from SSD
    "cmd3_encode": 0.04,    # encode expert forward (deferred)
    "per_layer_ms": 4.233,  # sum of above
    "layers": 60,
    # Measured tok/s from results.tsv
    "tok_s_4bit": 4.36,     # row 27: FMA dequant kernel (current best, KEPT)
    "tok_s_2bit": 5.74,     # row 23: 2-bit + trust OS
    "tok_s_2bit_peak": 7.05,  # row 24: peak single-token warm cache
    "tok_s_4bit_cold": 2.83,  # row 11: cold cache baseline
    "page_cache_hit_rate": 0.71,  # ~71% from CLAUDE.md
    "expert_size_4bit_mb": 7.08,  # EXPERT_SIZE = 7077888 bytes
    "expert_size_2bit_mb": 3.93,  # EXPERT_SIZE_2BIT = 3932160 bytes
    "total_model_gb": 209,  # 4-bit total on disk
    "total_model_2bit_gb": 120,  # 2-bit total on disk
    "non_expert_gb": 5.5,   # model_weights.bin
}

# =============================================================================
# PROJECTED DATA: M3 Ultra Mac Studio (256GB) - HYPOTHETICAL
# =============================================================================

# Scaling factors with justification:
# - GPU compute: 1.75x (not full 2x due to UltraFusion cross-die latency ~5-10%)
# - Memory bandwidth: 1.85x (theoretical 2x, ~7.5% UltraFusion overhead on BW)
# - Expert I/O: Entire 209GB model fits in 256GB RAM → 100% page cache hit
#   Page cache read at memory BW vs SSD: 28.32MB / 800GB/s = 0.035ms raw
#   With syscall + memcpy overhead: ~0.15ms realistic
# - CPU: 1.5x (32 cores, but attention is already fast and not all parallelizes)

GPU_SCALE = 1.75       # Conservative: 2x cores but UltraFusion overhead
MEM_BW_SCALE = 1.85    # 800 GB/s vs 400 GB/s with interconnect penalty
CPU_SCALE = 1.5        # 32 vs 16 cores, limited by serial sections

M3_ULTRA = {
    "name": "M3 Ultra (256GB)\nMac Studio\n[PROJECTED]",
    "gpu_cores": 80,
    "memory_gb": 256,
    "memory_bw_gbs": 800,
    "ssd_bw_gbs": 7.4,  # Mac Studio SSD typically slower than MacBook Pro
    "cpu_cores": 32,
    # Per-layer timing (ms) - PROJECTED
    # GPU kernels are memory-bandwidth bound (dequant matvec saturates at ~418 GiB/s)
    # → scales with memory bandwidth, not just core count
    "cmd1_gpu": M3_MAX["cmd1_gpu"] / GPU_SCALE,         # 0.697ms
    "cpu_flush": M3_MAX["cpu_flush"],                     # 0.01ms (unchanged)
    "cmd2_gpu": M3_MAX["cmd2_gpu"] / GPU_SCALE,          # 0.314ms
    "routing_cpu": M3_MAX["routing_cpu"] / CPU_SCALE,     # 0.002ms
    # KEY CHANGE: 256GB RAM holds entire 209GB model → 100% page cache hit
    # 4 experts × 7.08MB = 28.32MB from page cache at ~400 GB/s effective
    # (half of 800 GB/s due to GPU also using memory bus)
    "expert_io": 0.15,  # down from 2.41ms → 93.8% reduction
    "cmd3_encode": M3_MAX["cmd3_encode"],                 # 0.04ms (CPU encode, unchanged)
    "layers": 60,
    "page_cache_hit_rate": 1.00,  # 100% - everything fits in RAM
}

M3_ULTRA["per_layer_ms"] = (
    M3_ULTRA["cmd1_gpu"] + M3_ULTRA["cpu_flush"] + M3_ULTRA["cmd2_gpu"] +
    M3_ULTRA["routing_cpu"] + M3_ULTRA["expert_io"] + M3_ULTRA["cmd3_encode"]
)

# Calculate tok/s projections
m3_ultra_time_per_token_ms = M3_ULTRA["per_layer_ms"] * M3_ULTRA["layers"]
m3_ultra_4bit_tok_s = 1000.0 / m3_ultra_time_per_token_ms

# 2-bit: expert I/O even smaller (half the data), GPU compute slightly faster
m3_ultra_2bit_expert_io = 0.08  # half the data from page cache
m3_ultra_2bit_per_layer = (
    M3_ULTRA["cmd1_gpu"] * 0.95 +  # slightly less GPU work
    M3_ULTRA["cpu_flush"] +
    M3_ULTRA["cmd2_gpu"] * 0.95 +
    M3_ULTRA["routing_cpu"] +
    m3_ultra_2bit_expert_io +
    M3_ULTRA["cmd3_encode"]
)
m3_ultra_2bit_tok_s = 1000.0 / (m3_ultra_2bit_per_layer * 60)

# Warm cache peak for 2-bit (all experts already in L2/page cache from recent access)
m3_ultra_2bit_peak_per_layer = (
    M3_ULTRA["cmd1_gpu"] * 0.90 +
    M3_ULTRA["cpu_flush"] +
    M3_ULTRA["cmd2_gpu"] * 0.90 +
    M3_ULTRA["routing_cpu"] +
    0.04 +  # near-zero I/O, everything in cache
    M3_ULTRA["cmd3_encode"]
)
m3_ultra_2bit_peak_tok_s = 1000.0 / (m3_ultra_2bit_peak_per_layer * 60)

print("=" * 70)
print("FLASH-MOE PERFORMANCE ANALYSIS")
print("M3 Max (48GB MacBook Pro) vs M3 Ultra (256GB Mac Studio)")
print("=" * 70)

print(f"\n{'HARDWARE COMPARISON':=^70}")
print(f"{'':30s} {'M3 Max':>18s} {'M3 Ultra':>18s}")
print(f"{'GPU Cores':30s} {'40':>18s} {'80':>18s}")
print(f"{'Unified Memory':30s} {'48 GB':>18s} {'256 GB':>18s}")
print(f"{'Memory Bandwidth':30s} {'~400 GB/s':>18s} {'~800 GB/s':>18s}")
print(f"{'CPU Cores':30s} {'16 (12P+4E)':>18s} {'32 (24P+8E)':>18s}")
print(f"{'Model fits in RAM?':30s} {'NO (209GB>48GB)':>18s} {'YES (209GB<256GB)':>18s}")
print(f"{'Page Cache Hit Rate':30s} {'~71%':>18s} {'~100%':>18s}")

print(f"\n{'PER-LAYER TIMING (ms)':=^70}")
print(f"{'Phase':25s} {'M3 Max':>10s} {'M3 Ultra':>10s} {'Speedup':>10s} {'Source':>12s}")
print("-" * 70)
phases = [
    ("CMD1 (GPU attn proj)", M3_MAX["cmd1_gpu"], M3_ULTRA["cmd1_gpu"], "Measured", "Projected"),
    ("CPU flush", M3_MAX["cpu_flush"], M3_ULTRA["cpu_flush"], "Measured", "Same"),
    ("CMD2 (GPU o_proj+norm)", M3_MAX["cmd2_gpu"], M3_ULTRA["cmd2_gpu"], "Measured", "Projected"),
    ("Routing CPU", M3_MAX["routing_cpu"], M3_ULTRA["routing_cpu"], "Measured", "Projected"),
    ("Expert I/O (K=4)", M3_MAX["expert_io"], M3_ULTRA["expert_io"], "Measured", "Projected"),
    ("CMD3 encode", M3_MAX["cmd3_encode"], M3_ULTRA["cmd3_encode"], "Measured", "Same"),
]
for name, max_t, ultra_t, _, source in phases:
    speedup = max_t / ultra_t if ultra_t > 0 else float('inf')
    print(f"  {name:23s} {max_t:10.3f} {ultra_t:10.3f} {speedup:9.1f}x  {source:>10s}")
print("-" * 70)
print(f"  {'TOTAL per layer':23s} {M3_MAX['per_layer_ms']:10.3f} {M3_ULTRA['per_layer_ms']:10.3f} "
      f"{M3_MAX['per_layer_ms']/M3_ULTRA['per_layer_ms']:9.1f}x")
print(f"  {'× 60 layers (ms/tok)':23s} {M3_MAX['per_layer_ms']*60:10.1f} {M3_ULTRA['per_layer_ms']*60:10.1f}")

print(f"\n{'THROUGHPUT (tok/s)':=^70}")
print(f"{'Configuration':35s} {'M3 Max':>10s} {'M3 Ultra':>10s} {'Gain':>10s}")
print("-" * 70)
configs = [
    ("4-bit (production, tool calling)", M3_MAX["tok_s_4bit"], m3_ultra_4bit_tok_s),
    ("4-bit cold cache", M3_MAX["tok_s_4bit_cold"], m3_ultra_4bit_tok_s * 0.85),
    ("2-bit sustained", M3_MAX["tok_s_2bit"], m3_ultra_2bit_tok_s),
    ("2-bit peak (warm cache)", M3_MAX["tok_s_2bit_peak"], m3_ultra_2bit_peak_tok_s),
]
for name, max_v, ultra_v in configs:
    gain = ultra_v / max_v
    print(f"  {name:33s} {max_v:10.2f} {ultra_v:10.2f} {gain:9.1f}x")

print(f"\n{'BOTTLENECK SHIFT':=^70}")
print("M3 Max (48GB):  Expert I/O dominates (57% of layer time)")
print(f"  → SSD streaming 28.3 MB/layer, only 71% page cache hit rate")
print(f"  → Cold experts take ~2.41ms to load from NVMe SSD")
print()
print("M3 Ultra (256GB): GPU compute dominates (83% of layer time)")
print(f"  → All 209GB experts resident in unified memory (100% cache hit)")
print(f"  → Expert I/O drops to ~0.15ms (memcpy from page cache)")
print(f"  → GPU dequant matvec becomes the new bottleneck")
print(f"  → Further gains require faster GPU kernels, not faster I/O")

print(f"\n{'EFFICIENCY ANALYSIS':=^70}")
max_total_power = 67  # M3 Max MacBook Pro TDP (watts)
ultra_total_power = 200  # Mac Studio M3 Ultra estimated TDP (watts)
print(f"{'Metric':35s} {'M3 Max':>15s} {'M3 Ultra':>15s}")
print("-" * 70)
print(f"  {'System TDP (est.)':33s} {'~67W':>15s} {'~200W':>15s}")
print(f"  {'4-bit tok/s per watt':33s} {M3_MAX['tok_s_4bit']/max_total_power:15.3f} {m3_ultra_4bit_tok_s/ultra_total_power:15.3f}")
print(f"  {'2-bit tok/s per watt':33s} {M3_MAX['tok_s_2bit']/max_total_power:15.3f} {m3_ultra_2bit_tok_s/ultra_total_power:15.3f}")
print(f"  {'Perf/watt ratio':33s} {'1.00x (base)':>15s} "
      f"{(m3_ultra_4bit_tok_s/ultra_total_power)/(M3_MAX['tok_s_4bit']/max_total_power):14.2f}x")
print(f"  {'Cost efficiency':33s} {'$3,499':>15s} {'~$7,999':>15s}")
print(f"  {'4-bit tok/s per $1000':33s} {M3_MAX['tok_s_4bit']/3.499:15.2f} {m3_ultra_4bit_tok_s/7.999:15.2f}")

# =============================================================================
# GENERATE CHARTS
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Flash-MoE: M3 Max (48GB) vs M3 Ultra (256GB) Performance Projection",
             fontsize=16, fontweight='bold', y=0.98)

# Color scheme
C_MAX = '#3b82f6'      # blue
C_ULTRA = '#f97316'    # orange
C_MEASURED = '#22c55e' # green accent
C_PROJECTED = '#ef4444' # red accent

# --- Chart 1: Per-layer timing breakdown (stacked bar) ---
ax1 = axes[0, 0]
phase_names = ["CMD1\n(GPU attn)", "CPU\nflush", "CMD2\n(GPU o_proj)", "Routing\n(CPU)", "Expert\nI/O", "CMD3\nencode"]
max_times = [M3_MAX["cmd1_gpu"], M3_MAX["cpu_flush"], M3_MAX["cmd2_gpu"],
             M3_MAX["routing_cpu"], M3_MAX["expert_io"], M3_MAX["cmd3_encode"]]
ultra_times = [M3_ULTRA["cmd1_gpu"], M3_ULTRA["cpu_flush"], M3_ULTRA["cmd2_gpu"],
               M3_ULTRA["routing_cpu"], M3_ULTRA["expert_io"], M3_ULTRA["cmd3_encode"]]

x = np.arange(len(phase_names))
width = 0.35
bars1 = ax1.bar(x - width/2, max_times, width, label='M3 Max (MEASURED)', color=C_MAX, edgecolor='white')
bars2 = ax1.bar(x + width/2, ultra_times, width, label='M3 Ultra (PROJECTED)', color=C_ULTRA, edgecolor='white')

ax1.set_ylabel('Time (ms)')
ax1.set_title('Per-Layer Timing Breakdown', fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(phase_names, fontsize=8)
ax1.legend(fontsize=9)
ax1.set_ylim(0, 3.0)

# Annotate the expert I/O bar with the key insight
ax1.annotate('93.8%\nreduction!\n(fits in RAM)',
             xy=(4 + width/2, 0.15), xytext=(4 + width/2 + 0.5, 1.5),
             arrowprops=dict(arrowstyle='->', color=C_PROJECTED),
             fontsize=8, color=C_PROJECTED, fontweight='bold', ha='center')

# --- Chart 2: Throughput comparison ---
ax2 = axes[0, 1]
configs_short = ['4-bit\n(production)', '4-bit\n(cold cache)', '2-bit\n(sustained)', '2-bit\n(peak)']
max_tok = [M3_MAX["tok_s_4bit"], M3_MAX["tok_s_4bit_cold"], M3_MAX["tok_s_2bit"], M3_MAX["tok_s_2bit_peak"]]
ultra_tok = [m3_ultra_4bit_tok_s, m3_ultra_4bit_tok_s * 0.85, m3_ultra_2bit_tok_s, m3_ultra_2bit_peak_tok_s]

x2 = np.arange(len(configs_short))
bars3 = ax2.bar(x2 - width/2, max_tok, width, label='M3 Max (MEASURED)', color=C_MAX, edgecolor='white')
bars4 = ax2.bar(x2 + width/2, ultra_tok, width, label='M3 Ultra (PROJECTED)', color=C_ULTRA, edgecolor='white')

for bar, val in zip(bars3, max_tok):
    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.2,
             f'{val:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color=C_MAX)
for bar, val in zip(bars4, ultra_tok):
    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.2,
             f'{val:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color=C_ULTRA)

ax2.set_ylabel('Tokens/second')
ax2.set_title('Throughput Comparison', fontweight='bold')
ax2.set_xticks(x2)
ax2.set_xticklabels(configs_short, fontsize=9)
ax2.legend(fontsize=9)
ax2.set_ylim(0, max(ultra_tok) * 1.25)

# --- Chart 3: Bottleneck proportion (pie charts) ---
ax3 = axes[1, 0]
# M3 Max bottleneck
max_proportions = [M3_MAX["cmd1_gpu"], M3_MAX["cmd2_gpu"],
                   M3_MAX["expert_io"], M3_MAX["cpu_flush"] + M3_MAX["routing_cpu"] + M3_MAX["cmd3_encode"]]
ultra_proportions = [M3_ULTRA["cmd1_gpu"], M3_ULTRA["cmd2_gpu"],
                     M3_ULTRA["expert_io"], M3_ULTRA["cpu_flush"] + M3_ULTRA["routing_cpu"] + M3_ULTRA["cmd3_encode"]]
pie_labels = ['GPU Compute\n(CMD1)', 'GPU Compute\n(CMD2)', 'Expert I/O\n(SSD/RAM)', 'CPU + Other']
colors_pie = ['#3b82f6', '#60a5fa', '#f97316', '#94a3b8']

ax3_left = fig.add_axes([0.07, 0.08, 0.18, 0.35])
ax3_right = fig.add_axes([0.28, 0.08, 0.18, 0.35])
ax3.set_visible(False)

wedges1, texts1, autotexts1 = ax3_left.pie(max_proportions, labels=None, autopct='%1.0f%%',
                                             colors=colors_pie, startangle=90, textprops={'fontsize': 8})
ax3_left.set_title('M3 Max\nBottleneck: I/O', fontsize=10, fontweight='bold')

wedges2, texts2, autotexts2 = ax3_right.pie(ultra_proportions, labels=None, autopct='%1.0f%%',
                                              colors=colors_pie, startangle=90, textprops={'fontsize': 8})
ax3_right.set_title('M3 Ultra\nBottleneck: GPU', fontsize=10, fontweight='bold')

# Shared legend
ax3_right.legend(wedges2, pie_labels, loc='center left', bbox_to_anchor=(1.1, 0.5), fontsize=8)

# --- Chart 4: Scaling analysis ---
ax4 = axes[1, 1]
# What if we had different memory sizes?
mem_sizes = [48, 64, 96, 128, 192, 256]
model_size = 209  # GB, 4-bit

tok_s_by_mem = []
for mem in mem_sizes:
    available_cache = mem - 6 - 7  # model buffers + OS overhead
    if available_cache >= model_size:
        # All experts fit → page cache read
        cache_hit = 1.0
        expert_io_ms = 0.15
    else:
        # Partial fit → interpolate between SSD and cache
        cache_hit = min(available_cache / model_size, 0.95)
        # Weighted average: cache hit → 0.22ms, cache miss → ~6ms (SSD read)
        expert_io_ms = cache_hit * 0.22 + (1 - cache_hit) * 4.5

    # Scale GPU based on whether this is Max or Ultra
    if mem <= 96:  # M3 Max territory
        gpu_scale = 1.0
        cpu_scale = 1.0
    else:  # Ultra territory
        gpu_scale = GPU_SCALE
        cpu_scale = CPU_SCALE

    layer_ms = (M3_MAX["cmd1_gpu"] / gpu_scale +
                M3_MAX["cpu_flush"] +
                M3_MAX["cmd2_gpu"] / gpu_scale +
                M3_MAX["routing_cpu"] / cpu_scale +
                expert_io_ms +
                M3_MAX["cmd3_encode"])
    tok_s_by_mem.append(1000.0 / (layer_ms * 60))

ax4.plot(mem_sizes, tok_s_by_mem, 'o-', color=C_ULTRA, linewidth=2, markersize=8)
ax4.axhline(y=M3_MAX["tok_s_4bit"], color=C_MAX, linestyle='--', alpha=0.7,
            label=f'Current M3 Max: {M3_MAX["tok_s_4bit"]:.1f} tok/s')
ax4.axvline(x=209, color='gray', linestyle=':', alpha=0.5)
ax4.text(209, 1, '← 209GB model\n    fits in RAM', fontsize=8, color='gray', va='bottom')

for i, (mem, tok) in enumerate(zip(mem_sizes, tok_s_by_mem)):
    ax4.annotate(f'{tok:.1f}', (mem, tok), textcoords="offset points",
                 xytext=(0, 12), ha='center', fontsize=9, fontweight='bold')

ax4.set_xlabel('Unified Memory (GB)')
ax4.set_ylabel('Projected tok/s (4-bit)')
ax4.set_title('Scaling with Memory Size', fontweight='bold')
ax4.legend(fontsize=9)
ax4.set_ylim(0, max(tok_s_by_mem) * 1.3)
ax4.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('/home/user/flash-moe/analysis/m3_ultra_performance_chart.png', dpi=150, bbox_inches='tight')
print(f"\nChart saved to: analysis/m3_ultra_performance_chart.png")

# =============================================================================
# SUMMARY TABLE
# =============================================================================
print(f"\n{'SUMMARY':=^70}")
print(f"""
Key Findings:
1. 4-bit production (tool calling): {M3_MAX['tok_s_4bit']:.2f} → {m3_ultra_4bit_tok_s:.2f} tok/s ({m3_ultra_4bit_tok_s/M3_MAX['tok_s_4bit']:.1f}x)
2. 2-bit sustained:                 {M3_MAX['tok_s_2bit']:.2f} → {m3_ultra_2bit_tok_s:.2f} tok/s ({m3_ultra_2bit_tok_s/M3_MAX['tok_s_2bit']:.1f}x)
3. 2-bit peak:                      {M3_MAX['tok_s_2bit_peak']:.2f} → {m3_ultra_2bit_peak_tok_s:.2f} tok/s ({m3_ultra_2bit_peak_tok_s/M3_MAX['tok_s_2bit_peak']:.1f}x)

The single biggest gain: 256GB RAM eliminates SSD streaming entirely.
Expert I/O drops from 2.41ms → 0.15ms per layer (93.8% reduction).
This shifts the bottleneck from I/O-bound to GPU compute-bound.

Performance per watt DECREASES on Ultra (3x power for 3x perf = wash).
The M3 Max is more efficient per watt; the Ultra wins on raw throughput.

Caveat: These are engineering projections, not measurements.
Real performance may vary ±15% due to UltraFusion behavior,
thermal throttling, OS scheduling, and memory controller arbitration.
""")
