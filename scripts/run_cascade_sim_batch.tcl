# ==============================================================================
# run_cascade_sim_batch.tcl
# Runs simulation on the REAL user project: D:/vivado_projects/ProTENS_V3/ProTENS_V3.xpr
# ==============================================================================

set xpr_file "D:/vivado_projects/ProTENS_V3/ProTENS_V3.xpr"

puts "======================================================================"
puts "  OPENING REAL VIVADO PROJECT: $xpr_file"
puts "======================================================================"
open_project $xpr_file

set tb_file "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/tb/tb_v3_cascade_pipeline.v"
puts ">>> Setting tb_v3_cascade_pipeline as simulation top..."
set_property top tb_v3_cascade_pipeline [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
set_property include_dirs [list "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl"] [get_filesets sim_1]
set_property include_dirs [list "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl"] [get_filesets sources_1]
update_compile_order -fileset sim_1

puts ">>> Launching Behavioral Simulation..."
launch_simulation
run all

puts "======================================================================"
puts "  SIMULATION FINISHED!"
puts "======================================================================"
close_sim
close_project
exit
