# ==============================================================================
# run_cascade_sim.tcl
# Autonomous 3-Stage Cascaded Neural Pipeline Simulation in Vivado
# Stimulus: cascade.img / cascade.hex (Speaker at Podium Photo)
# Flow: 64x64x3 RGB Camera Frame -> P-Net -> 0-LUT RGB2Gray -> Face-CNN M4
#
# Run in Vivado Tcl Console:
#   source C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/scripts/run_cascade_sim.tcl
# ==============================================================================

set tb_dir "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/tb"

puts "======================================================================"
puts "  LAUNCHING PROTENS-V3.4M COMPLETE 3-STAGE CASCADE SIMULATION"
puts "  Input Stimulus: cascade.img / cascade.hex (64x64x3 RGB Photo)"
puts "  Cascade Flow: Stage 1 P-Net -> Stage 2 RGB2Gray -> Stage 3 Face-CNN"
puts "======================================================================"

puts ">>> Adding tb_v3_cascade_pipeline.v to sim_1 fileset..."
add_files -fileset sim_1 -norecurse $tb_dir/tb_v3_cascade_pipeline.v
set_property top tb_v3_cascade_pipeline [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
update_compile_order -fileset sim_1

puts ">>> Launching Behavioral Simulation..."
launch_simulation

puts ">>> Running simulation to completion..."
run all

puts "======================================================================"
puts "  SIMULATION COMPLETED! Check console output above for bit-exact PASS."
puts "======================================================================"
