# ==============================================================================
# add_v3_rtl.tcl - Add all ProTENS-V V3 RTL files & Testbench to Open Project
# Run this inside Vivado Tcl Console:
#   source C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/add_v3_rtl.tcl
# ==============================================================================

set rtl_dir "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl"
set tb_dir  "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/tb"

puts ">>> [1/5] Adding RTL Verilog files..."
add_files [glob $rtl_dir/*.v]

puts ">>> [2/5] Setting accelerator_pkg.vh as Global Include..."
add_files $rtl_dir/accelerator_pkg.vh
set_property is_global_include true [get_files $rtl_dir/accelerator_pkg.vh]

puts ">>> [3/5] Setting Include Directories..."
set_property include_dirs $rtl_dir [current_fileset]
set_property include_dirs $rtl_dir [get_filesets sim_1]

puts ">>> [4/5] Adding Face-CNN Testbench to Simulation Sources..."
add_files -fileset sim_1 $tb_dir/tb_v3_face_cnn.v

puts ">>> [5/5] Setting Top Modules and updating compile order..."
set_property top top [current_fileset]
set_property top tb_v3_face_cnn [get_filesets sim_1]

update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

puts "=========================================================================="
puts ">>> SUCCESS: All 33 RTL files, headers, and testbench are added!"
puts ">>> Design Top    : top (top.v)"
puts ">>> Simulation Top: tb_v3_face_cnn (tb_v3_face_cnn.v)"
puts "=========================================================================="
