# ==============================================================================
# Vivado TCL Build Script: ProTENS-V V3.0 on PYNQ-Z2 (XC7Z020CLG400-1)
# ==============================================================================

set project_name "protensv_pynq"
set project_dir  "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq"
set hdl_dir      "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/rtl/hdl_v2/hdl"
set pynq_out     "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq"

# 1. Create Vivado Project
file mkdir $project_dir
create_project $project_name $project_dir -part xc7z020clg400-1 -force

# 2. Add Synthesizable RTL Files and Headers
set rtl_files [glob -nocomplain "$hdl_dir/*.v" "$hdl_dir/*.vh"]
add_files -fileset sources_1 $rtl_files
set_property file_type "Verilog Header" [get_files "$hdl_dir/accelerator_pkg.vh"]
set_property is_global_include true [get_files "$hdl_dir/accelerator_pkg.vh"]
set_property include_dirs $hdl_dir [current_fileset]
update_compile_order -fileset sources_1

# 3. Create Block Design
create_bd_design "protensv_bd"

# 4. Instantiate Zynq PS
set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]

# Configure Zynq PS with basic PYNQ-Z2 settings (DDR, M_AXI_GP0, FCLK0=100MHz)
set_property -dict [list \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_UIPARAM_DDR_ENABLE {1} \
    CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41J256M16 RE-125} \
    CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {32 Bit} \
    CONFIG.PCW_UART1_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_USE_FABRIC_INTERRUPT {1} \
    CONFIG.PCW_IRQ_F2P_INTR {1} \
] $ps7

# 5. Instantiate ProTENS-V AXI Wrapper Module
set accel [create_bd_cell -type module -reference protensv_axi_wrapper protensv_axi_wrapper_0]

# 6. Run Connection Automation to automatically connect AXI Interconnect, Clocks, Resets
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Master "/processing_system7_0/M_AXI_GP0" intc_ip "Auto" Clk_xbar "Auto" Clk_master "Auto" Clk_slave "Auto" }  [get_bd_intf_pins protensv_axi_wrapper_0/s_axi]

# Connect Interrupt to Zynq PS IRQ_F2P
connect_bd_net [get_bd_pins protensv_axi_wrapper_0/interrupt] [get_bd_pins processing_system7_0/IRQ_F2P]

# V3.0: Expand AXI Slave aperture from 64K to 256K for 4x Weight + 2x Activation BRAM
set_property range 256K [get_bd_addr_segs {processing_system7_0/Data/SEG_protensv_axi_wrapper_0_reg0}]

# 7. Validate and Save Block Design
validate_bd_design
save_bd_design

# 8. Generate Wrapper
set bd_file [get_files "protensv_bd.bd"]
set wrapper_file [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper_file
update_compile_order -fileset sources_1

puts "================================================================="
puts "ProTENS-V Block Design generated and validated successfully!"
puts "To launch bitstream generation, execute: "
puts "  launch_runs impl_1 -to_step write_bitstream -jobs 4"
puts "================================================================="
