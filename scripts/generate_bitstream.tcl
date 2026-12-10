# ==============================================================================
# Generate Bitstream and Export PYNQ Overlay (Full Clean Rebuild)
# ==============================================================================
open_project C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq/protensv_pynq.xpr

puts "Setting top module to protensv_bd_wrapper..."
set_property top protensv_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

puts "All runs in project: [get_runs]"

# Reset all relevant synthesis and implementation runs (including OOC IP runs)
foreach r [get_runs] {
    if {[string match "*protensv_axi_wrapper*" $r] || [string match "*synth_1" $r] || [string match "*impl_1" $r]} {
        puts "Resetting run: $r"
        catch {reset_run $r}
    }
}

set accel_run [get_runs -filter {NAME =~ "*protensv_axi_wrapper*"}]
if {$accel_run ne ""} {
    puts "Launching out-of-context run: $accel_run..."
    launch_runs $accel_run -jobs 4
    wait_on_run $accel_run
}

puts "Launching synth_1..."
launch_runs synth_1 -jobs 4
wait_on_run synth_1

puts "Launching impl_1 to write_bitstream..."
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

set bit_src "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq/protensv_pynq.runs/impl_1/protensv_bd_wrapper.bit"
set hwh_src "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq/protensv_pynq.gen/sources_1/bd/protensv_bd/hw_handoff/protensv_bd.hwh"
set bit_dst "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv.bit"
set hwh_dst "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv.hwh"

if {[file exists $bit_src]} {
    file copy -force $bit_src $bit_dst
    puts "Exported bitstream: $bit_dst"
} else {
    puts "ERROR: Bitstream file not found at $bit_src"
}

if {[file exists $hwh_src]} {
    file copy -force $hwh_src $hwh_dst
    puts "Exported hardware handoff: $hwh_dst"
} else {
    puts "ERROR: Hardware handoff file not found at $hwh_src"
}

puts "================================================================="
puts "ProTENS-V Bitstream generation and export COMPLETE!"
puts "Overlay ready for PYNQ-Z2 deployment in pynq/ folder."
puts "================================================================="
