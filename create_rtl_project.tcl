# ==============================================================================
# create_rtl_project.tcl - Creates a Pure Standalone PL RTL Vivado Project
# Zero Block Design (BD), Zero PS/AXI overhead, 100% Pure Hardware Accelerator
# ==============================================================================

set proj_dir "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_rtl"
set rtl_dir  "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl"
set tb_dir   "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/tb"

file mkdir $proj_dir
create_project -force protensv_v3_rtl $proj_dir -part xc7z020clg400-1

# Add all PL RTL Verilog files
add_files [glob $rtl_dir/*.v]
add_files $rtl_dir/accelerator_pkg.vh
set_property is_global_include true [get_files $rtl_dir/accelerator_pkg.vh]

# Add Testbench to Simulation Sources
add_files -fileset sim_1 $tb_dir/tb_v3_face_cnn.v

# Configure Top Modules
set_property top top [current_fileset]
set_property top tb_v3_face_cnn [get_filesets sim_1]

# Configure Include Directories
set_property include_dirs $rtl_dir [current_fileset]
set_property include_dirs $rtl_dir [get_filesets sim_1]

update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

puts "=========================================================================="
puts ">>> SUCCESS! Pure PL RTL Project created:"
puts "    $proj_dir/protensv_v3_rtl.xpr"
puts ">>> Design Top    : top (4-Core Systolic Tensor NPU)"
puts ">>> Simulation Top: tb_v3_face_cnn"
puts "=========================================================================="
