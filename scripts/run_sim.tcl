# ==============================================================================
# run_sim.tcl: Run Behavioral Simulation of AXI Image Write & BRAM Fix
# Run this inside the Vivado Tcl Console: source scripts/run_sim.tcl
# ==============================================================================

set tb_file "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl/hdl_v2/tb/tb_axi_image_write_test.v"

puts ">>> Adding testbench to sim_1 fileset..."
add_files -fileset sim_1 -norecurse $tb_file

puts ">>> Setting tb_axi_image_write_test as top simulation module..."
set_property top tb_axi_image_write_test [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
update_compile_order -fileset sim_1

puts ">>> Launching Behavioral Simulation..."
launch_simulation

puts ">>> Running simulation for 5 us..."
run 5 us

puts ">>> Simulation finished!"
