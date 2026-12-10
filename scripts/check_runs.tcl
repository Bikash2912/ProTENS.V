open_project C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq/protensv_pynq.xpr
foreach r [get_runs] {
    puts "RUN $r : [get_property STATUS $r]"
}
