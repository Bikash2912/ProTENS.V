read_verilog [glob C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl/hdl_v2/hdl/*.v]
read_verilog [glob C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl/hdl_v2/hdl/*.vh]
set_property file_type "Verilog Header" [get_files C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl/hdl_v2/hdl/accelerator_pkg.vh]
set_property is_global_include true [get_files C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl/hdl_v2/hdl/accelerator_pkg.vh]
synth_design -top protensv_axi_wrapper -part xc7z020clg400-1
report_utilization -hierarchical -file C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/utilization_bram.rpt
