# ==============================================================================
# retarget_kria.tcl
# Retargets ProTENS-V Vivado project to AMD Xilinx Kria KV260 / K26 SOM
# Target Part: xck26-sfvc784-2LV-c (Zynq UltraScale+ MPSoC)
# Slices: 117,120 LUTs, 1,248 DSPs, 64 UltraRAM blocks
# ==============================================================================

puts "======================================================================"
puts "  RETARGETING PROTENS-V3.4M TO AMD XILINX KRIA KV260 (xck26-sfvc784-2LV-c)"
puts "======================================================================"

# 1. Update Project Part
set_property part xck26-sfvc784-2LV-c [current_project]
puts "[OK] Changed target part to: xck26-sfvc784-2LV-c"

# 2. Reset and Run Synthesis
puts "[...] Launching Synthesis on Kria K26 fabric..."
reset_run synth_1
launch_runs synth_1 -jobs 8
wait_on_run synth_1

open_run synth_1
report_utilization -file utilization_kria_synth.rpt
puts "[OK] Synthesis complete! Created utilization_kria_synth.rpt"

# 3. Launch Implementation (Placement + Routing)
puts "[...] Launching Implementation (place_design + route_design)..."
launch_runs impl_1 -jobs 8
wait_on_run impl_1

open_run impl_1
report_utilization -file utilization_kria_impl.rpt
report_timing_summary -file timing_kria_impl.rpt

puts "======================================================================"
puts "  IMPLEMENTATION COMPLETE ON KRIA KV260!"
puts "  Check utilization_kria_impl.rpt and timing_kria_impl.rpt"
puts "======================================================================"
