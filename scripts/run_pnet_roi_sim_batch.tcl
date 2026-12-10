# ==============================================================================
# run_pnet_roi_sim_batch.tcl
# Non-project batch mode simulation runner for P-Net ROI Extraction Testbench
# Real Vivado Project: D:/vivado_projects/ProTENS_V3/ProTENS_V3.xpr
# ==============================================================================

set xpr_file "D:/vivado_projects/ProTENS_V3/ProTENS_V3.xpr"

puts "======================================================================"
puts "  OPENING VIVADO PROJECT: $xpr_file"
puts "======================================================================"
open_project $xpr_file

set tb_file "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/tb/tb_v3_pnet_roi.v"
puts ">>> Adding and setting tb_v3_pnet_roi as simulation top..."
add_files -fileset sim_1 -norecurse $tb_file
set_property top tb_v3_pnet_roi [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
set_property include_dirs [list "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl"] [get_filesets sim_1]
set_property include_dirs [list "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl"] [get_filesets sources_1]
update_compile_order -fileset sim_1

puts ">>> Launching P-Net ROI Behavioral Simulation..."
launch_simulation
run all

puts "======================================================================"
puts "  P-NET ROI SIMULATION FINISHED SUCCESSFULLY!"
puts "======================================================================"
close_sim
close_project
exit
