# ==============================================================================
# run_face_cnn_sim.tcl
# Autonomous Face-CNN Hardware Simulation on ProTENS-V3.4M (Vivado 2024.1)
# Executes all 8 Test Cases (7 Golden Subject Identities + 1 User Photo)
#
# Run inside Vivado Tcl Console:
#   source C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/scripts/run_face_cnn_sim.tcl
# ==============================================================================

set proj_dir "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0"
set tb_file  "$proj_dir/tb/tb_v3_face_cnn.v"

puts "======================================================================"
puts "  LAUNCHING PROTENS-V3.4M AUTONOMOUS FACE-CNN HARDWARE SIMULATION"
puts "  Model: 8-Layer M4-Accelerated Deep Face Recognizer"
puts "  Stimulus: 8 Test Cases (7 Golden Identities + User Uploaded Photo)"
puts "======================================================================"

puts ">>> Adding tb_v3_face_cnn.v to sim_1 fileset..."
add_files -fileset sim_1 -norecurse $tb_file
set_property top tb_v3_face_cnn [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
update_compile_order -fileset sim_1

puts ">>> Launching Vivado Behavioral Simulation..."
launch_simulation

puts ">>> Running simulation to completion..."
run all

puts "======================================================================"
puts "  SIMULATION COMPLETED! Check console output above for bit-exact PASS."
puts "======================================================================"
