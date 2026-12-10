open_project C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq/protensv_pynq.xpr
puts "Launching impl_1 to write_bitstream..."
reset_run impl_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

set bit_src "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq/protensv_pynq.runs/impl_1/protensv_bd_wrapper.bit"
set hwh_src "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq/protensv_pynq.gen/sources_1/bd/protensv_bd/hw_handoff/protensv_bd.hwh"
set bit_dst "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv.bit"
set hwh_dst "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv.hwh"

if {[file exists $bit_src]} {
    file copy -force $bit_src $bit_dst
    puts "Exported bitstream: $bit_dst"
}
if {[file exists $hwh_src]} {
    file copy -force $hwh_src $hwh_dst
    puts "Exported hardware handoff: $hwh_dst"
}
puts "Bitstream and HWH ready in pynq/ directory!"
